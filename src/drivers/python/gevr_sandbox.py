"""
src/gevr_sandbox.py — Hardened sandboxed execution environment.

Enforces AST security inspection (SecurityPolicy), POSIX RLIMIT_AS/DATA/CPU bounds,
network socket isolation, ephemeral filesystem confinement, declarative domain
`runtime_setup`, and explicit caller-declared input asset staging.
"""
from __future__ import annotations

import ast
import atexit
import base64
import builtins
import contextlib
import ctypes
import errno as _errno
import importlib
import inspect as _inspect
import io as _io
import json
import logging
import math
import multiprocessing
import os
import platform
import select as _select
import shutil
import signal
import socket as _real_socket
import struct as _struct
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple, Union

try:
    import resource as _resource
except ImportError:  # pragma: no cover
    _resource = None  # type: ignore[assignment]

try:
    from ...config import settings
    from ...language_backend import get_active_language_backend
    from .security_policy import (
        DEFAULT_CAPABILITY_MODULES as _SP_CAP_MODS,
        NON_OVERRIDABLE_BLOCKED_MODULES as _SP_BLOCKED_MODS,
        SecurityPolicy,
        SecurityViolationError,
        _SecurityVisitor as _UnifiedSecurityASTVisitor,
    )
except (ImportError, ValueError):
    from config import settings
    from language_backend import get_active_language_backend
    from security_policy import (
        DEFAULT_CAPABILITY_MODULES as _SP_CAP_MODS,
        NON_OVERRIDABLE_BLOCKED_MODULES as _SP_BLOCKED_MODS,
        SecurityPolicy,
        SecurityViolationError,
        _SecurityVisitor as _UnifiedSecurityASTVisitor,
    )

logger = logging.getLogger(__name__)
_BLOCKED_MODULES = tuple(dict.fromkeys((*_SP_BLOCKED_MODS, *_SP_CAP_MODS.keys())))


class SandboxTimeoutError(TimeoutError):
    """Raised when execution exceeds the allocated wall-clock time limit."""


class _SecurityASTVisitor(_UnifiedSecurityASTVisitor):
    """Unified AST security visitor backed by security_policy._SecurityVisitor."""

    def __init__(self, policy: Optional[Any] = None) -> None:
        super().__init__(policy=policy)


def _enforce_posix_resource_limits(
    max_memory_mb: int = 3072,
    max_cpu_seconds: int = 30,
    max_fsize_mb: int = 64,
    max_nofile: int = 256,
) -> None:
    if _resource is None:
        return
    try:
        env_mem = os.environ.get("STRATA_SANDBOX_MAX_MEMORY_MB")
        if env_mem:
            try:
                max_memory_mb = int(env_mem)
            except ValueError:
                pass
        mem_bytes = int(max_memory_mb) * 1024 * 1024
        if hasattr(_resource, "RLIMIT_AS"):
            _, hard_as = _resource.getrlimit(_resource.RLIMIT_AS)
            target_as = mem_bytes if hard_as == _resource.RLIM_INFINITY else min(mem_bytes, hard_as)
            _resource.setrlimit(_resource.RLIMIT_AS, (target_as, target_as))
        if hasattr(_resource, "RLIMIT_DATA"):
            _, hard_data = _resource.getrlimit(_resource.RLIMIT_DATA)
            target_data = mem_bytes if hard_data == _resource.RLIM_INFINITY else min(mem_bytes, hard_data)
            _resource.setrlimit(_resource.RLIMIT_DATA, (target_data, target_data))
        if hasattr(_resource, "RLIMIT_CORE"):
            _resource.setrlimit(_resource.RLIMIT_CORE, (0, 0))
        if hasattr(_resource, "RLIMIT_FSIZE"):
            fsize_b = max(1, int(max_fsize_mb)) * 1024 * 1024
            _, hard_fs = _resource.getrlimit(_resource.RLIMIT_FSIZE)
            t_fs = fsize_b if hard_fs == _resource.RLIM_INFINITY else min(fsize_b, hard_fs)
            _resource.setrlimit(_resource.RLIMIT_FSIZE, (t_fs, t_fs))
        if hasattr(_resource, "RLIMIT_NOFILE"):
            _, hard_nf = _resource.getrlimit(_resource.RLIMIT_NOFILE)
            t_nf = int(max_nofile) if hard_nf == _resource.RLIM_INFINITY else min(int(max_nofile), hard_nf)
            _resource.setrlimit(_resource.RLIMIT_NOFILE, (t_nf, t_nf))
    except (OSError, ValueError) as exc:
        logger.debug("[SANDBOX] RLIMIT setup skipped: %s", exc)

    try:
        cpu_s = max(1, int(max_cpu_seconds))
        if hasattr(_resource, "RLIMIT_CPU"):
            _, hard_cpu = _resource.getrlimit(_resource.RLIMIT_CPU)
            target_cpu = cpu_s if hard_cpu == _resource.RLIM_INFINITY else min(cpu_s, hard_cpu)
            _resource.setrlimit(_resource.RLIMIT_CPU, (target_cpu, target_cpu))
    except (OSError, ValueError) as exc:
        logger.debug("[SANDBOX] RLIMIT_CPU setup skipped: %s", exc)


_PR_SET_NO_NEW_PRIVS = 38
_CLONE_NEWUSER = 0x10000000
_CLONE_NEWNET = 0x40000000
_SYS_LANDLOCK_CREATE_RULESET = 444
_SYS_LANDLOCK_ADD_RULE = 445
_SYS_LANDLOCK_RESTRICT_SELF = 446
_LANDLOCK_RULE_PATH_BENEATH = 1
_LANDLOCK_FS_EXECUTE = 1 << 0
_LANDLOCK_FS_WRITE_FILE = 1 << 1
_LANDLOCK_FS_READ_FILE = 1 << 2
_LANDLOCK_FS_READ_DIR = 1 << 3
_LANDLOCK_FS_ALL_V1 = 0x1FFF
_LANDLOCK_DIR_RO = _LANDLOCK_FS_EXECUTE | _LANDLOCK_FS_READ_FILE | _LANDLOCK_FS_READ_DIR
_LANDLOCK_FILE_RO = _LANDLOCK_FS_EXECUTE | _LANDLOCK_FS_READ_FILE
_LANDLOCK_FILE_RW = _LANDLOCK_FS_READ_FILE | _LANDLOCK_FS_WRITE_FILE


class _LandlockRulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _LandlockPathBeneathAttr(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int32),
    ]


def _apply_linux_kernel_confinement(
    ephemeral_root: Path,
    allowed_read_roots: Set[str],
    allow_network: bool,
) -> Tuple[str, List[str]]:
    """
    Apply best-effort Linux kernel confinement (NO_NEW_PRIVS, network namespace, Landlock ABI >= 1).
    Returns `(isolation_tier, kernel_enforcements)`.
    """
    if not sys.platform.startswith("linux"):
        return "rlimit_process_isolated", []
    enforced: List[str] = []
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        libc.prctl.argtypes = [ctypes.c_int, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_ulong]
        libc.prctl.restype = ctypes.c_int
        libc.unshare.argtypes = [ctypes.c_int]
        libc.unshare.restype = ctypes.c_int
        libc.syscall.restype = ctypes.c_long
    except OSError as exc:
        logger.debug("[SANDBOX] libc load skipped: %s", exc)
        return "rlimit_process_isolated", enforced

    # 1. Disable privilege escalation (required for unprivileged Landlock).
    try:
        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) == 0:
            enforced.append("no_new_privs")
    except (OSError, ValueError) as exc:
        logger.debug("[SANDBOX] PR_SET_NO_NEW_PRIVS skipped: %s", exc)

    # 2. Unprivileged network namespace isolation when network capability is absent.
    if not allow_network:
        try:
            if libc.unshare(_CLONE_NEWUSER | _CLONE_NEWNET) == 0:
                enforced.append("netns")
        except (OSError, ValueError) as exc:
            logger.debug("[SANDBOX] unshare(USER|NET) skipped: %s", exc)

    # 3. Landlock filesystem confinement on supported architectures (x86_64 / aarch64).
    arch = platform.machine().lower()
    if arch in ("x86_64", "amd64", "aarch64", "arm64") and hasattr(os, "O_PATH"):
        ruleset_fd = -1
        try:
            attr = _LandlockRulesetAttr(handled_access_fs=_LANDLOCK_FS_ALL_V1)
            ruleset_fd = int(
                libc.syscall(
                    _SYS_LANDLOCK_CREATE_RULESET,
                    ctypes.byref(attr),
                    ctypes.sizeof(attr),
                    0,
                )
            )
            if ruleset_fd >= 0:
                def _add_path_rule(p_str: str, access_mask: int) -> None:
                    fd = -1
                    try:
                        fd = os.open(p_str, os.O_PATH | os.O_CLOEXEC)
                        pb = _LandlockPathBeneathAttr(
                            allowed_access=access_mask,
                            parent_fd=fd,
                        )
                        libc.syscall(
                            _SYS_LANDLOCK_ADD_RULE,
                            ruleset_fd,
                            _LANDLOCK_RULE_PATH_BENEATH,
                            ctypes.byref(pb),
                            0,
                        )
                    except OSError:
                        pass
                    finally:
                        if fd >= 0:
                            try:
                                os.close(fd)
                            except OSError:
                                pass

                # Writable ephemeral sandbox dir only (never grant RWX on shared host /dev/shm).
                _add_path_rule(str(ephemeral_root), _LANDLOCK_FS_ALL_V1)

                # Safe character devices required by stdlib / C extensions.
                for dev_file in ("/dev/null", "/dev/urandom", "/dev/zero", "/dev/random"):
                    if os.path.exists(dev_file):
                        _add_path_rule(dev_file, _LANDLOCK_FILE_RW)

                # Read-only runtime/system roots (never host cwd, /home, /proc, or /sys).
                ro_candidates: Set[str] = set(allowed_read_roots) | {
                    "/etc/ld.so.cache",
                    "/etc/ld.so.conf",
                    "/etc/ld.so.conf.d",
                    "/etc/fonts",
                    "/etc/ssl",
                    "/etc/localtime",
                    "/etc/nsswitch.conf",
                    "/dev",
                }
                for ro_p in sorted(ro_candidates):
                    if not ro_p or not os.path.exists(ro_p):
                        continue
                    if os.path.isdir(ro_p):
                        _add_path_rule(ro_p, _LANDLOCK_DIR_RO)
                    else:
                        _add_path_rule(ro_p, _LANDLOCK_FILE_RO)

                rc_res = int(libc.syscall(_SYS_LANDLOCK_RESTRICT_SELF, ruleset_fd, 0))
                if rc_res == 0:
                    enforced.append("landlock")
        except (OSError, ValueError) as exc:
            logger.debug("[SANDBOX] Landlock confinement skipped: %s", exc)
        finally:
            if ruleset_fd >= 0:
                try:
                    os.close(ruleset_fd)
                except OSError:
                    pass

    if "netns" in enforced or "landlock" in enforced:
        return "os_kernel_confined", enforced
    return "rlimit_process_isolated", enforced


def _disable_network_sockets(
    allow_network: bool = False,
    policy_denials: Optional[List[str]] = None,
) -> None:
    if allow_network:
        return

    def _blocked_socket(*args: Any, **kwargs: Any) -> Any:
        if policy_denials is not None:
            policy_denials.append("net")
        raise SecurityViolationError(
            "Network socket creation is prohibited in the sandbox unless the 'net' capability is granted."
        )

    _real_socket.socket = _blocked_socket  # type: ignore[misc,assignment]
    _real_socket.create_connection = _blocked_socket  # type: ignore[assignment]


def _create_confined_open(
    allowed_read_roots: Set[str],
    allowed_write_roots: Set[str],
    allowed_write_files: Set[str],
    policy_denials: Optional[List[str]] = None,
) -> Callable[..., Any]:
    real_open = builtins.open

    def _is_under(path: Path, roots: Set[str]) -> bool:
        p_str = str(path)
        for r in roots:
            if p_str == r or p_str.startswith(r.rstrip(os.sep) + os.sep):
                return True
        return False

    stdlib_root = Path(os.__file__).resolve().parent
    site_packages_root = stdlib_root / "site-packages"

    def _confined_open(file: Any, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if isinstance(file, int):
            in_stdlib = False
            try:
                caller_file = str(sys._getframe(1).f_code.co_filename or "")
                if caller_file and caller_file != "<sandbox>":
                    c_path = Path(caller_file).resolve()
                    in_stdlib = _is_under(c_path, {str(stdlib_root)}) and not _is_under(
                        c_path, {str(site_packages_root)}
                    )
            except Exception:
                in_stdlib = False
            if not in_stdlib:
                if policy_denials is not None:
                    policy_denials.append("fs")
                raise SecurityViolationError("Opening raw file descriptors is prohibited in the sandbox.")
            return real_open(file, mode, *args, **kwargs)
        raw_str = os.fspath(file)
        if isinstance(raw_str, bytes):
            raw_str = raw_str.decode("utf-8", errors="replace")

        resolved = Path(raw_str).resolve()
        res_str = str(resolved)
        if res_str == "/proc" or res_str.startswith("/proc/") or res_str == "/sys" or res_str.startswith("/sys/"):
            if policy_denials is not None:
                policy_denials.append("fs")
            raise SecurityViolationError(
                f"Sandbox access denied for kernel virtual filesystem path '{raw_str}'."
            )
        is_write = any(m in mode for m in ("w", "a", "x", "+"))
        if is_write:
            if res_str not in allowed_write_files and not _is_under(resolved, allowed_write_roots):
                if policy_denials is not None:
                    policy_denials.append("fs")
                raise SecurityViolationError(
                    f"Sandbox write access denied for path '{raw_str}'."
                )
        else:
            if (
                res_str not in ("/dev/null", "/dev/urandom", "/dev/zero")
                and not _is_under(resolved, allowed_read_roots)
                and res_str not in allowed_write_files
            ):
                if policy_denials is not None:
                    policy_denials.append("fs")
                raise SecurityViolationError(
                    f"Sandbox read access denied for arbitrary filesystem path '{raw_str}'."
                )
        return real_open(file, mode, *args, **kwargs)

    return _confined_open


_SAFE_OS_PATH_ATTRS: Tuple[str, ...] = (
    "join", "split", "splitext", "basename", "dirname", "normpath",
    "abspath", "relpath", "realpath", "exists", "isfile", "isdir",
    "getsize", "commonpath", "commonprefix", "expanduser", "isabs",
    "sep", "altsep", "extsep", "pathsep", "curdir", "pardir", "devnull",
)


def _create_sanitized_os_path():
    import os as _real_os
    _real_path = _real_os.path

    class _SanitizedOSPath:
        def __getattr__(self, name: str) -> Any:
            if name not in _SAFE_OS_PATH_ATTRS:
                raise SecurityViolationError(f"Access to restricted attribute 'os.path.{name}' is prohibited in sandbox.")
            return getattr(_real_path, name)

    return _SanitizedOSPath()


_SAFE_OS_CONSTANTS: Tuple[str, ...] = (
    "sep", "altsep", "extsep", "pathsep", "linesep",
    "curdir", "pardir", "devnull", "name",
)
_SAFE_INHERITED_ENV_KEYS: Tuple[str, ...] = (
    "PATH", "LANG", "LC_ALL", "LC_CTYPE", "LD_LIBRARY_PATH",
    "SDL_VIDEODRIVER", "SDL_AUDIODRIVER", "MPLBACKEND",
    "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
)
_FORBIDDEN_SETUP_ENV_KEYS: Set[str] = {
    "LD_PRELOAD", "LD_LIBRARY_PATH", "LD_AUDIT",
    "PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP", "PYTHONUSERBASE",
}


def _create_sanitized_os(
    ephemeral_root: Optional[Path] = None,
    sandbox_env: Optional[Dict[str, str]] = None,
):
    """Strict allowlist proxy for `os` exposing only safe path/constant/ephemeral operations."""
    import os as _real_os

    env_copy: Dict[str, str] = dict(sandbox_env or {})
    eph_res = ephemeral_root.resolve() if ephemeral_root is not None else None
    safe_path_proxy = _create_sanitized_os_path()

    def _require_ephemeral(raw_p: Any, op_name: str) -> Path:
        if eph_res is None:
            raise SecurityViolationError(f"Operating system operation 'os.{op_name}' is prohibited in sandbox.")
        p_str = os.fspath(raw_p)
        if isinstance(p_str, bytes):
            p_str = p_str.decode("utf-8", errors="replace")
        cand = Path(p_str)
        target = (eph_res / cand).resolve() if not cand.is_absolute() else cand.resolve()
        if not target.is_relative_to(eph_res):
            raise SecurityViolationError(f"Path '{p_str}' escapes ephemeral sandbox directory for 'os.{op_name}'.")
        return target

    class _SanitizedOS:
        path = safe_path_proxy
        environ = env_copy
        fspath = staticmethod(_real_os.fspath)

        @staticmethod
        def getenv(key: str, default: Any = None) -> Any:
            return env_copy.get(str(key), default)

        @staticmethod
        def getcwd() -> str:
            return str(eph_res) if eph_res is not None else "."

        @staticmethod
        def mkdir(path_arg: Any, mode: int = 0o777, *args: Any, **kwargs: Any) -> None:
            del args, kwargs
            target = _require_ephemeral(path_arg, "mkdir")
            _real_os.mkdir(str(target), mode)

        @staticmethod
        def makedirs(name_arg: Any, mode: int = 0o777, exist_ok: bool = False) -> None:
            target = _require_ephemeral(name_arg, "makedirs")
            _real_os.makedirs(str(target), mode=mode, exist_ok=exist_ok)

        @staticmethod
        def listdir(path_arg: Any = ".") -> List[str]:
            target = _require_ephemeral(path_arg, "listdir")
            return _real_os.listdir(str(target))

        @staticmethod
        def urandom(size: int) -> bytes:
            if not isinstance(size, int) or isinstance(size, bool) or size < 0 or size > 1_048_576:
                raise SecurityViolationError("os.urandom size must be an integer in [0, 1048576].")
            return _real_os.urandom(size)

        def __getattr__(self, name: str) -> Any:
            if name in _SAFE_OS_CONSTANTS:
                return getattr(_real_os, name)
            raise SecurityViolationError(f"Operating system operation 'os.{name}' is prohibited in sandbox.")

    return _SanitizedOS()


def _create_restricted_import(
    sec_policy: Optional[Any] = None,
    ephemeral_root: Optional[Path] = None,
    sandbox_env: Optional[Dict[str, str]] = None,
):
    sanitized_os = _create_sanitized_os(ephemeral_root=ephemeral_root, sandbox_env=sandbox_env)
    sanitized_os_path = sanitized_os.path

    def _restricted_import(name: str, globals=None, locals=None, fromlist=(), level: int = 0):
        root_module = name.split(".")[0]
        if sec_policy is not None:
            allowed, reason = sec_policy.is_module_allowed(name)
            if not allowed:
                raise SecurityViolationError(f"Import of module '{name}' is blocked: {reason}")
        elif root_module in _BLOCKED_MODULES:
            raise SecurityViolationError(f"Import of restricted module '{root_module}' is blocked.")

        if name == "os.path" or name.startswith("os.path."):
            for item in fromlist or ():
                if item == "*" or item not in _SAFE_OS_PATH_ATTRS:
                    raise SecurityViolationError(f"Importing '{item}' from '{name}' is prohibited in sandbox.")
            return sanitized_os_path if fromlist else sanitized_os

        if root_module == "os":
            allowed_os_items = set(_SAFE_OS_CONSTANTS) | {"path", "environ", "getenv", "getcwd", "fspath", "mkdir", "makedirs", "listdir", "urandom"}
            for item in fromlist or ():
                if item == "*" or item not in allowed_os_items:
                    raise SecurityViolationError(f"Importing '{item}' from 'os' is prohibited in sandbox.")
            return sanitized_os

        return builtins.__import__(name, globals, locals, fromlist, level)

    return _restricted_import


class ASTLoopBounder(ast.NodeTransformer):
    """Bound unbounded while loops during smoke-test verification."""

    def __init__(self, max_iters: int = 5) -> None:
        super().__init__()
        self.max_iters = max_iters
        self._loop_count = 0

    def visit_While(self, node: ast.While) -> Any:
        self.generic_visit(node)
        self._loop_count += 1
        counter_name = f"_strata_iter_{self._loop_count}"
        inc_stmt = ast.AugAssign(
            target=ast.Name(id=counter_name, ctx=ast.Store()),
            op=ast.Add(),
            value=ast.Constant(value=1),
        )
        check_stmt = ast.If(
            test=ast.Compare(
                left=ast.Name(id=counter_name, ctx=ast.Load()),
                ops=[ast.Gt()],
                comparators=[ast.Constant(value=self.max_iters)],
            ),
            body=[ast.Break()],
            orelse=[],
        )
        node.body = [inc_stmt, check_stmt] + node.body
        init_stmt = ast.Assign(
            targets=[ast.Name(id=counter_name, ctx=ast.Store())],
            value=ast.Constant(value=0),
        )
        return [init_stmt, node]


_SANDBOX_MP_CTX: Any = None
_SANDBOX_CTX_LOCK = threading.Lock()
_SANDBOX_WARMUP_STARTED = False


_MAX_IPC_FRAME_BYTES: int = 16 * 1024 * 1024
_MAX_IPC_BYTES_FIELD: int = _MAX_IPC_FRAME_BYTES // 2


def _json_safe(value: Any, *, _depth: int = 0) -> Any:
    """Convert sandbox values strictly into JSON-safe primitives (zero pickle execution)."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"__strata_float__": str(value)}
    if isinstance(value, (bytes, bytearray)):
        raw_b = bytes(value)
        if len(raw_b) > _MAX_IPC_BYTES_FIELD:
            return f"<bytes_truncated:{len(raw_b)}>"
        return {"__strata_bytes_b64__": base64.b64encode(raw_b).decode("ascii")}
    if _depth >= 6:
        return f"<max_depth:{type(value).__name__}>"
    if isinstance(value, list):
        return [_json_safe(x, _depth=_depth + 1) for x in value[:1024]]
    if isinstance(value, tuple):
        return {"__strata_tuple__": [_json_safe(x, _depth=_depth + 1) for x in value[:1024]]}
    if isinstance(value, dict):
        return {
            str(k): _json_safe(v, _depth=_depth + 1)
            for k, v in list(value.items())[:512]
        }
    try:
        item_fn = getattr(value, "item", None)
        is_0d = callable(item_fn) and getattr(value, "ndim", None) == 0
    except (PermissionError, AttributeError, RuntimeError):
        return f"<unserializable:{type(value).__name__}>"
    if is_0d:
        try:
            scalar = item_fn()
            if isinstance(scalar, (bool, int, float, str, bytes)) or scalar is None:
                return _json_safe(scalar, _depth=_depth + 1)
        except (ValueError, TypeError):
            pass
    return f"<unserializable:{type(value).__name__}>"


def _json_restore(value: Any) -> Any:
    """Restore STRATA-tagged JSON primitives back to bytes/tuple/non-finite float safely."""
    if isinstance(value, list):
        return [_json_restore(x) for x in value]
    if isinstance(value, dict):
        if len(value) == 1:
            if "__strata_bytes_b64__" in value and isinstance(value["__strata_bytes_b64__"], str):
                try:
                    return base64.b64decode(value["__strata_bytes_b64__"].encode("ascii"))
                except ValueError:
                    return b""
            if "__strata_tuple__" in value and isinstance(value["__strata_tuple__"], list):
                return tuple(_json_restore(x) for x in value["__strata_tuple__"])
            if "__strata_float__" in value and isinstance(value["__strata_float__"], str):
                try:
                    return float(value["__strata_float__"])
                except ValueError:
                    return float("nan")
        return {str(k): _json_restore(v) for k, v in value.items()}
    return value


def _encode_ipc_json_bytes(obj: Any) -> bytes:
    """Encode an IPC object into bounded UTF-8 JSON bytes."""
    data = json.dumps(_json_safe(obj), ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(data) > _MAX_IPC_FRAME_BYTES:
        raise ValueError(f"IPC JSON frame size {len(data)} exceeds limit {_MAX_IPC_FRAME_BYTES}")
    return data


def _decode_ipc_json_bytes(data: bytes) -> Optional[Any]:
    """Decode bounded UTF-8 JSON bytes safely without pickle."""
    if not data or len(data) > _MAX_IPC_FRAME_BYTES:
        return None
    try:
        return _json_restore(json.loads(data.decode("utf-8")))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return None


def _write_all_fd(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(data)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise BrokenPipeError("Short write to sandbox pipe")
        written += n


def _send_framed_fd(fd: int, obj: Any) -> None:
    data = _encode_ipc_json_bytes(obj)
    _write_all_fd(fd, _struct.pack("!Q", len(data)))
    _write_all_fd(fd, data)


def _recv_exact_fd(fd: int, n_bytes: int, deadline: float) -> Tuple[Optional[bytes], bool]:
    """Read exactly `n_bytes` from `fd` before `deadline`, returning `(data_or_None, timed_out)`."""
    chunks: List[bytes] = []
    remaining_bytes = n_bytes
    while remaining_bytes > 0:
        timeout_rem = deadline - time.monotonic()
        if timeout_rem <= 0.0:
            return None, True
        rlist, _, _ = _select.select([fd], [], [], min(timeout_rem, 0.25))
        if not rlist:
            continue
        chunk = os.read(fd, min(65536, remaining_bytes))
        if not chunk:
            return None, False
        chunks.append(chunk)
        remaining_bytes -= len(chunk)
    return b"".join(chunks), False


def _recv_framed_fd(fd: int, timeout_s: float) -> Tuple[Optional[Any], bool]:
    """Read a length-prefixed bounded JSON payload from `fd` within `timeout_s`."""
    deadline = time.monotonic() + max(float(timeout_s), 0.05)
    hdr, timed_out = _recv_exact_fd(fd, 8, deadline)
    if timed_out:
        return None, True
    if hdr is None or len(hdr) < 8:
        return None, False
    (payload_len,) = _struct.unpack("!Q", hdr)
    if payload_len == 0 or payload_len > _MAX_IPC_FRAME_BYTES:
        return None, False
    body, timed_out = _recv_exact_fd(fd, payload_len, deadline)
    if timed_out:
        return None, True
    if body is None:
        return None, False
    return _decode_ipc_json_bytes(body), False


class _FdResultConn:
    """Minimal single-write JSON sender wrapping an OS pipe write descriptor."""

    def __init__(self, write_fd: int) -> None:
        self._fd: Optional[int] = write_fd

    def send(self, obj: Any) -> None:
        if self._fd is not None:
            _send_framed_fd(self._fd, obj)

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


class _BytesResultConn:
    """Wrapper over a multiprocessing Connection enforcing JSON-bytes-only IPC."""

    def __init__(self, conn: Any) -> None:
        self._conn = conn

    def send(self, obj: Any) -> None:
        if self._conn is not None:
            self._conn.send_bytes(_encode_ipc_json_bytes(obj))

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None


def _zygote_loop(req_conn: Any, resp_conn: Any) -> None:
    """
    Pristine single-threaded CPU zygote worker spawned once per process.
    For each job, forks an isolated grandchild to execute `_sandbox_worker_exec`
    with zero CUDA/thread contamination while communicating strictly via bounded JSON bytes.
    """
    # Scrub sensitive host environment variables at zygote startup before handling any jobs.
    try:
        _zig_env = {k: os.environ[k] for k in _SAFE_INHERITED_ENV_KEYS if k in os.environ}
        os.environ.clear()
        os.environ.update(_zig_env)
    except OSError:
        pass
    try:
        while True:
            try:
                raw_job = req_conn.recv_bytes(_MAX_IPC_FRAME_BYTES)
            except (EOFError, BrokenPipeError, OSError, ValueError):
                break
            job = _decode_ipc_json_bytes(raw_job)
            if job is None:
                break

            worker_args, exec_timeout = job
            r_fd, w_fd = os.pipe()
            try:
                pid = os.fork()
            except OSError as fork_err:
                for fd in (r_fd, w_fd):
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                resp_conn.send_bytes(_encode_ipc_json_bytes((None, 1, False, f"fork failed: {fork_err}")))
                continue

            if pid == 0:
                try:
                    os.setsid()
                except OSError:
                    pass
                try:
                    os.close(r_fd)
                except OSError:
                    pass
                for conn_obj in (req_conn, resp_conn):
                    try:
                        conn_obj.close()
                    except OSError:
                        pass
                fd_conn = _FdResultConn(w_fd)
                (
                    code_str,
                    context,
                    runtime_aliases,
                    smoke_test,
                    egress_set,
                    mem_limit,
                    cpu_limit,
                    allowed_caps_list,
                    staged_inputs,
                    capture_egress,
                    max_egress_bytes,
                    runtime_setups,
                ) = worker_args
                try:
                    _sandbox_worker_exec(
                        code_str,
                        context,
                        runtime_aliases,
                        fd_conn,
                        smoke_test=smoke_test,
                        egress_paths=egress_set,
                        max_memory_mb=mem_limit,
                        max_cpu_seconds=cpu_limit,
                        allowed_capabilities=allowed_caps_list,
                        ingress_paths=staged_inputs,
                        capture_egress=capture_egress,
                        max_egress_bytes=max_egress_bytes,
                        runtime_setups=runtime_setups,
                    )
                except BaseException:
                    pass
                finally:
                    fd_conn.close()
                    os._exit(0)

            try:
                os.close(w_fd)
            except OSError:
                pass

            payload: Optional[Dict[str, Any]] = None
            timed_out = False
            try:
                payload, timed_out = _recv_framed_fd(r_fd, exec_timeout)
            except (OSError, ValueError) as recv_err:
                logger.debug("[SANDBOX] Zygote grandchild recv error: %s", recv_err)
                payload = None
            finally:
                try:
                    os.close(r_fd)
                except OSError:
                    pass

            if timed_out:
                try:
                    os.killpg(pid, signal.SIGKILL)
                except ProcessLookupError:
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass

            exitcode = 1
            try:
                _, status = os.waitpid(pid, 0)
                if os.WIFEXITED(status):
                    exitcode = os.WEXITSTATUS(status)
                elif os.WIFSIGNALED(status):
                    exitcode = -os.WTERMSIG(status)
            except ChildProcessError:
                exitcode = 1

            resp_conn.send_bytes(_encode_ipc_json_bytes((payload, exitcode, timed_out, None)))
    except BaseException:
        pass
    finally:
        for conn_obj in (req_conn, resp_conn):
            try:
                conn_obj.close()
            except OSError:
                pass


class _SandboxZygoteManager:
    """Thread-safe controller managing the single spawned clean fork zygote."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: Any = None
        self._req_conn: Any = None
        self._resp_conn: Any = None

    def _close_locked(self) -> None:
        if self._req_conn is not None:
            try:
                self._req_conn.send_bytes(_encode_ipc_json_bytes(None))
            except (OSError, ValueError):
                pass
            try:
                self._req_conn.close()
            except OSError:
                pass
            self._req_conn = None
        if self._resp_conn is not None:
            try:
                self._resp_conn.close()
            except OSError:
                pass
            self._resp_conn = None
        if self._proc is not None:
            try:
                self._proc.join(timeout=0.5)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=0.5)
            except (OSError, ValueError):
                pass
            self._proc = None

    def _ensure_started_locked(self) -> None:
        if self._proc is not None and self._proc.is_alive() and self._req_conn is not None and self._resp_conn is not None:
            return
        self._close_locked()
        ctx = multiprocessing.get_context("spawn")
        p_req_r, p_req_w = ctx.Pipe(duplex=False)
        p_resp_r, p_resp_w = ctx.Pipe(duplex=False)
        proc = ctx.Process(target=_zygote_loop, args=(p_req_r, p_resp_w), daemon=True)
        proc.start()
        try:
            p_req_r.close()
        except OSError:
            pass
        try:
            p_resp_w.close()
        except OSError:
            pass
        self._proc = proc
        self._req_conn = p_req_w
        self._resp_conn = p_resp_r

    def warmup(self) -> None:
        with self._lock:
            self._ensure_started_locked()

    def shutdown(self) -> None:
        with self._lock:
            self._close_locked()

    def run_job(
        self,
        worker_args: Tuple[Any, ...],
        exec_timeout: float,
    ) -> Tuple[Optional[Dict[str, Any]], int, bool, Optional[str]]:
        with self._lock:
            for attempt in range(2):
                try:
                    self._ensure_started_locked()
                    self._req_conn.send_bytes(_encode_ipc_json_bytes((worker_args, exec_timeout)))
                    outer_wait = max(float(exec_timeout) + 2.0, 2.5)
                    if not self._resp_conn.poll(timeout=outer_wait):
                        self._close_locked()
                        return None, 1, True, None
                    raw_resp = self._resp_conn.recv_bytes(_MAX_IPC_FRAME_BYTES)
                    decoded = _decode_ipc_json_bytes(raw_resp)
                    if not isinstance(decoded, tuple) or len(decoded) != 4:
                        return None, 1, False, "malformed zygote IPC response"
                    return decoded
                except (EOFError, BrokenPipeError, ConnectionResetError, OSError, ValueError) as pipe_err:
                    self._close_locked()
                    if attempt == 1:
                        return None, 1, False, f"zygote IPC error: {pipe_err}"
            return None, 1, False, "zygote execution unavailable"


_SANDBOX_ZYGOTE_MANAGER = _SandboxZygoteManager()
atexit.register(_SANDBOX_ZYGOTE_MANAGER.shutdown)


def _should_use_sandbox_zygote() -> bool:
    if not sys.platform.startswith("linux") or not hasattr(os, "fork"):
        return False
    if os.environ.get("STRATA_SANDBOX_ZYGOTE", "1").strip() == "0":
        return False
    forced = os.environ.get("STRATA_SANDBOX_START_METHOD", "").strip().lower()
    if forced in ("spawn", "forkserver"):
        return False
    return True


def _get_sandbox_mp_context() -> Any:
    global _SANDBOX_MP_CTX
    if _SANDBOX_MP_CTX is not None:
        return _SANDBOX_MP_CTX
    with _SANDBOX_CTX_LOCK:
        if _SANDBOX_MP_CTX is not None:
            return _SANDBOX_MP_CTX
        forced = os.environ.get("STRATA_SANDBOX_START_METHOD", "").strip().lower()
        if forced == "spawn":
            _SANDBOX_MP_CTX = multiprocessing.get_context("spawn")
            return _SANDBOX_MP_CTX
        if sys.platform.startswith("linux") and "forkserver" in multiprocessing.get_all_start_methods():
            try:
                _SANDBOX_MP_CTX = multiprocessing.get_context("forkserver")
                return _SANDBOX_MP_CTX
            except Exception as exc:
                logger.debug("[SANDBOX] forkserver init fallback to spawn: %s", exc)
        _SANDBOX_MP_CTX = multiprocessing.get_context("spawn")
        return _SANDBOX_MP_CTX


def warmup_sandbox_async() -> None:
    global _SANDBOX_WARMUP_STARTED
    if os.environ.get("STRATA_SANDBOX_WARMUP", "1") == "0":
        return
    with _SANDBOX_CTX_LOCK:
        if _SANDBOX_WARMUP_STARTED:
            return
        _SANDBOX_WARMUP_STARTED = True

    def _warm() -> None:
        try:
            if _should_use_sandbox_zygote():
                _SANDBOX_ZYGOTE_MANAGER.warmup()
                return
            ctx = _get_sandbox_mp_context()
            if getattr(ctx, "_name", "") == "forkserver":
                import multiprocessing.forkserver as _fs
                _fs.ensure_running()
        except Exception:
            pass

    threading.Thread(target=_warm, name="sandbox-zygote-warmup", daemon=True).start()


def _collect_setup_env_vars(runtime_setups: Optional[List[Dict[str, Any]]]) -> Dict[str, str]:
    """Collect sanitized env_vars declared by domain runtime setups (never LD_PRELOAD/PYTHONPATH)."""
    collected: Dict[str, str] = {}
    if not runtime_setups:
        return collected
    for setup in runtime_setups:
        if not isinstance(setup, dict):
            continue
        env_map = setup.get("env_vars") or {}
        if isinstance(env_map, dict):
            for k, v in env_map.items():
                ks = str(k or "").strip()
                if not ks or ks.upper() in _FORBIDDEN_SETUP_ENV_KEYS:
                    continue
                collected[ks] = str(v)
    return collected


def _apply_declarative_runtime_setups(
    parsed_ast: ast.AST,
    runtime_setups: Optional[List[Dict[str, Any]]],
    sec_policy: Any,
) -> None:
    """Apply guarded declarative pre-exec hooks strictly after sandbox confinement."""
    if not runtime_setups:
        return
    imported_roots: Set[str] = set()
    for node in ast.walk(parsed_ast):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".", 1)[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".", 1)[0])

    blocked_roots = set(_BLOCKED_MODULES) | {"os", "nt", "posix", "io", "_io"}
    for setup in runtime_setups:
        if not isinstance(setup, dict):
            continue
        for hook_spec in (setup.get("pre_exec_hooks") or ()):
            parts = str(hook_spec or "").strip().split(".")
            if len(parts) < 2 or not all(p.isidentifier() and not p.startswith("_") for p in parts):
                raise SecurityViolationError(f"Invalid pre_exec_hook specification '{hook_spec}'.")
            root_mod = parts[0]
            if root_mod in blocked_roots:
                raise SecurityViolationError(f"Blocked module '{root_mod}' in declarative pre_exec_hook '{hook_spec}'.")
            if sec_policy is not None and hasattr(sec_policy, "is_module_allowed"):
                allowed, reason = sec_policy.is_module_allowed(".".join(parts[:-1]))
                if not allowed:
                    raise SecurityViolationError(f"Declarative pre_exec_hook '{hook_spec}' rejected: {reason}")
            if root_mod not in imported_roots:
                continue
            mod_obj = importlib.import_module(".".join(parts[:-1]))
            fn = getattr(mod_obj, parts[-1], None)
            if callable(fn):
                fn()


_EXTRINSIC_MRO_NAMES: Set[str] = {
    "ModuleNotFoundError",
    "ImportError",
    "FileNotFoundError",
    "FileExistsError",
    "PermissionError",
    "TimeoutError",
    "ConnectionError",
    "URLError",
}
_EXTRINSIC_ERRNOS: Set[int] = {
    _errno.ENOENT,
    _errno.EACCES,
    _errno.EEXIST,
    _errno.ETIMEDOUT,
}
_AST_EXPR_KINDS = (ast.Call, ast.Subscript, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Attribute)
_AST_STMT_KINDS = (ast.For, ast.Assign, ast.AugAssign, ast.Return, ast.Assert, ast.Import, ast.ImportFrom)


def _find_failing_ast_node(parsed_ast: Optional[ast.AST], lineno: Optional[int]) -> Optional[ast.AST]:
    if parsed_ast is None or lineno is None:
        return None
    best_expr: Optional[Tuple[Tuple[int, int], ast.AST]] = None
    best_stmt: Optional[Tuple[Tuple[int, int], ast.AST]] = None
    for node in ast.walk(parsed_ast):
        ln = getattr(node, "lineno", None)
        end_ln = getattr(node, "end_lineno", ln)
        if ln is None:
            continue
        if not (ln <= lineno <= (end_ln if end_ln is not None else ln)):
            continue
        span = int((end_ln if end_ln is not None else ln) - ln)
        col = int(getattr(node, "col_offset", 0) or 0)
        key = (span, -col)
        if isinstance(node, _AST_EXPR_KINDS):
            if best_expr is None or key < best_expr[0]:
                best_expr = (key, node)
        elif isinstance(node, _AST_STMT_KINDS):
            if best_stmt is None or key < best_stmt[0]:
                best_stmt = (key, node)
    if best_expr is not None:
        return best_expr[1]
    if best_stmt is not None:
        return best_stmt[1]
    return None


def _check_call_signature_valid(
    node: Optional[ast.AST],
    exec_globals: Optional[Dict[str, Any]],
) -> Optional[bool]:
    if not isinstance(node, ast.Call):
        return None
    if any(isinstance(a, ast.Starred) for a in node.args) or any(kw.arg is None for kw in node.keywords):
        return None
    callee: Any = None
    found = False
    if isinstance(node.func, ast.Name):
        fn_name = node.func.id
        if isinstance(exec_globals, dict) and fn_name in exec_globals:
            callee = exec_globals[fn_name]
            found = True
        elif fn_name in builtins.__dict__:
            callee = builtins.__dict__[fn_name]
            found = True
    if not found:
        return None
    if not callable(callee):
        return False
    try:
        sig = _inspect.signature(callee)
        sig.bind(*([None] * len(node.args)), **{kw.arg: None for kw in node.keywords if kw.arg})
        return True
    except TypeError:
        return False
    except (ValueError, Exception):
        return None


def _build_exception_meta(
    exc: BaseException,
    parsed_ast: Optional[ast.AST] = None,
    *,
    is_security_policy: bool = False,
    exec_globals: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Extract structured, locale-independent exception metadata from Python exception & traceback."""
    exc_type = type(exc)
    mro = [c.__name__ for c in exc_type.__mro__ if isinstance(c, type)]
    raw_errno = getattr(exc, "errno", None)
    errno_val = int(raw_errno) if isinstance(raw_errno, int) else None

    if isinstance(exc, SyntaxError):
        return {
            "type_name": exc_type.__name__,
            "module": exc_type.__module__,
            "mro": mro,
            "origin_frame": "user_code",
            "ast_node_kind": "Syntax",
            "call_signature_valid": None,
            "is_security_policy": bool(is_security_policy),
            "errno": errno_val,
        }

    origin_frame = "harness"
    user_lineno: Optional[int] = None
    tb = exc.__traceback__
    if tb is not None:
        frames = traceback.extract_tb(tb)
        sb_frames = [f for f in frames if f.filename == "<sandbox>"]
        if sb_frames:
            user_lineno = sb_frames[-1].lineno
            if frames and frames[-1].filename == "<sandbox>":
                origin_frame = "user_code"
            else:
                origin_frame = "external_lib"
    failing_node = _find_failing_ast_node(parsed_ast, user_lineno)
    ast_kind = type(failing_node).__name__ if failing_node is not None else None
    call_sig_ok = (
        _check_call_signature_valid(failing_node, exec_globals)
        if isinstance(exc, TypeError) and isinstance(failing_node, ast.Call)
        else None
    )
    return {
        "type_name": exc_type.__name__,
        "module": exc_type.__module__,
        "mro": mro,
        "origin_frame": origin_frame,
        "ast_node_kind": ast_kind,
        "call_signature_valid": call_sig_ok,
        "is_security_policy": bool(is_security_policy),
        "errno": errno_val,
    }


def _sandbox_worker_exec(
    code_str: str,
    context: Dict[str, Any],
    runtime_aliases: Dict[str, str],
    result_conn: Any,
    smoke_test: bool = False,
    egress_paths: Optional[List[str]] = None,
    max_memory_mb: int = 8192,
    max_cpu_seconds: int = 30,
    allowed_capabilities: Optional[List[str]] = None,
    ingress_paths: Optional[List[str]] = None,
    capture_egress: bool = False,
    max_egress_bytes: int = 4 * 1024 * 1024,
    runtime_setups: Optional[List[Dict[str, Any]]] = None,
) -> None:
    """Subprocess worker executing code under AST, RLIMIT, socket, FS, and OS-kernel confinement."""
    allowed_caps_set = set(allowed_capabilities or [])
    if "STRATA_ALLOWED_CAPABILITIES" in os.environ:
        allowed_caps_set.update(c.strip() for c in os.environ["STRATA_ALLOWED_CAPABILITIES"].split(",") if c.strip())

    captured_stdout = _io.StringIO()
    captured_stderr = _io.StringIO()
    isolation_tier = "rlimit_process_isolated"
    kernel_enforcements: List[str] = []

    def _ipc_safe(value: Any) -> Any:
        return _json_safe(value)

    def _send_payload(payload_dict: Dict[str, Any]) -> None:
        payload_dict.setdefault("isolation_tier", isolation_tier)
        payload_dict.setdefault("kernel_enforcements", list(kernel_enforcements))
        try:
            if hasattr(result_conn, "send"):
                result_conn.send(payload_dict)
            elif hasattr(result_conn, "send_bytes"):
                result_conn.send_bytes(_encode_ipc_json_bytes(payload_dict))
        except (OSError, ValueError, TypeError):
            try:
                safe_payload = {
                    "success": bool(payload_dict.get("success", False)),
                    "returncode": int(payload_dict.get("returncode", 1)),
                    "stdout": str(payload_dict.get("stdout", "")),
                    "stderr": str(payload_dict.get("stderr", "")),
                    "error": str(payload_dict.get("error", "")),
                    "error_kind": payload_dict.get("error_kind"),
                    "results": {},
                    "egress": payload_dict.get("egress", {}),
                    "egress_bytes": {},
                    "isolation_tier": isolation_tier,
                    "kernel_enforcements": list(kernel_enforcements),
                }
                if hasattr(result_conn, "send"):
                    result_conn.send(safe_payload)
                elif hasattr(result_conn, "send_bytes"):
                    result_conn.send_bytes(_encode_ipc_json_bytes(safe_payload))
            except (OSError, ValueError, TypeError):
                pass
        finally:
            try:
                if hasattr(result_conn, "close"):
                    result_conn.close()
            except OSError:
                pass

    orig_cwd = os.getcwd()
    import _io as _c_io
    orig_builtins_open = None
    orig_io_open = None
    orig_cio_open = None

    with tempfile.TemporaryDirectory(prefix="strata_sandbox_") as ephemeral_dir:
        try:
            sec_policy = SecurityPolicy(allowed_capabilities=allowed_caps_set)
            parsed_ast = ast.parse(code_str)
            sec_policy.validate_ast(parsed_ast)

            if smoke_test:
                loop_limit = int(settings.smoke_test_loop_bound) if settings else 5
                parsed_ast = ASTLoopBounder(max_iters=loop_limit).visit(parsed_ast)
                ast.fix_missing_locations(parsed_ast)

            ephemeral_resolved = str(Path(ephemeral_dir).resolve())
            ephemeral_root_p = Path(ephemeral_resolved)
            cwd_resolved = str(Path(orig_cwd).resolve())
            allowed_write_roots = {ephemeral_resolved}
            allowed_write_files: Set[str] = set()
            for ep in egress_paths or []:
                if ep and str(ep).strip():
                    ep_s = str(ep).strip()
                    ep_cand = (ephemeral_root_p / ep_s).resolve() if not Path(ep_s).is_absolute() else Path(ep_s).resolve()
                    if not ep_cand.is_relative_to(ephemeral_root_p):
                        raise SecurityViolationError(
                            f"Egress path '{ep_s}' escapes ephemeral sandbox directory and is prohibited."
                        )
                    allowed_write_files.add(str(ep_cand))

            allowed_read_roots: Set[str] = {
                ephemeral_resolved,
                str(Path(sys.prefix).resolve()),
                str(Path(sys.exec_prefix).resolve()),
                str(Path(getattr(sys, "base_prefix", sys.prefix)).resolve()),
                str(Path(getattr(sys, "base_exec_prefix", sys.exec_prefix)).resolve()),
                "/usr",
                "/lib",
                "/lib64",
                "/etc/ld.so.cache",
                "/etc/fonts",
                "/etc/ssl",
            }
            for p in sys.path:
                if not p:
                    continue
                try:
                    rp = str(Path(p).resolve())
                except (OSError, ValueError):
                    continue
                if rp in ("", "/", cwd_resolved, "/proc", "/sys", "/home"):
                    continue
                if rp.startswith(("/proc/", "/sys/")):
                    continue
                if rp.startswith(cwd_resolved.rstrip(os.sep) + os.sep) and "site-packages" not in rp:
                    continue
                allowed_read_roots.add(rp)

            for asset_item in ingress_paths or ():
                if isinstance(asset_item, (tuple, list)) and len(asset_item) == 2:
                    src_abs, rel_raw = asset_item
                    rel_str = str(rel_raw or "").strip()
                    if not rel_str or os.path.isabs(rel_str):
                        continue
                    src_p = Path(str(src_abs)).resolve()
                else:
                    rel_str = str(asset_item or "").strip()
                    if not rel_str or os.path.isabs(rel_str):
                        continue
                    orig_cwd_res = Path(orig_cwd).resolve()
                    src_p = (orig_cwd_res / rel_str).resolve()
                    if not src_p.is_relative_to(orig_cwd_res):
                        continue
                dst_p = (ephemeral_root_p / rel_str).resolve()
                if not src_p.is_file() or not dst_p.is_relative_to(ephemeral_root_p):
                    continue
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(str(src_p), str(dst_p))

            setup_env = _collect_setup_env_vars(runtime_setups)
            clean_env: Dict[str, str] = {}
            for ek in _SAFE_INHERITED_ENV_KEYS:
                if ek in os.environ:
                    clean_env[ek] = os.environ[ek]
            clean_env["TMPDIR"] = ephemeral_resolved
            clean_env["TEMP"] = ephemeral_resolved
            clean_env["TMP"] = ephemeral_resolved
            clean_env["HOME"] = ephemeral_resolved
            clean_env["XDG_CACHE_HOME"] = ephemeral_resolved
            clean_env["MPLCONFIGDIR"] = ephemeral_resolved
            for sk, sv in setup_env.items():
                clean_env.setdefault(sk, sv)
            os.environ.clear()
            os.environ.update(clean_env)

            _enforce_posix_resource_limits(max_memory_mb=max_memory_mb, max_cpu_seconds=max_cpu_seconds)
            allow_net = bool(allowed_caps_set & {"net", "net.http", "net.tcp", "net.all"})
            policy_denials: List[str] = []
            _disable_network_sockets(allow_network=allow_net, policy_denials=policy_denials)
            os.chdir(ephemeral_dir)
            isolation_tier, kernel_enforcements = _apply_linux_kernel_confinement(
                ephemeral_root_p,
                allowed_read_roots,
                allow_network=allow_net,
            )

            confined_open = _create_confined_open(
                allowed_read_roots=allowed_read_roots,
                allowed_write_roots=allowed_write_roots,
                allowed_write_files=allowed_write_files,
                policy_denials=policy_denials,
            )
            orig_builtins_open = builtins.open
            orig_io_open = _io.open
            orig_cio_open = _c_io.open
            builtins.open = confined_open
            _io.open = confined_open
            _c_io.open = confined_open

            _apply_declarative_runtime_setups(parsed_ast, runtime_setups, sec_policy)

            safe_builtins: Dict[str, Any] = {
                k: v for k, v in builtins.__dict__.items()
                if k not in _SecurityASTVisitor.FORBIDDEN_CALLS
            }
            safe_builtins["__import__"] = _create_restricted_import(
                sec_policy,
                ephemeral_root=ephemeral_root_p,
                sandbox_env=clean_env,
            )
            safe_builtins["open"] = confined_open

            exec_globals: Dict[str, Any] = {
                "__builtins__": safe_builtins,
                "__name__": "__sandbox__",
                "__doc__": None,
            }
            exec_globals.update(context)

            compiled = compile(parsed_ast, filename="<sandbox>", mode="exec")
            sys_exit_code = 0
            with contextlib.redirect_stdout(captured_stdout), contextlib.redirect_stderr(captured_stderr):
                try:
                    exec(compiled, exec_globals)
                except SystemExit as sys_exit_exc:
                    code_val = sys_exit_exc.code
                    if isinstance(code_val, int):
                        sys_exit_code = code_val
                    elif code_val is not None:
                        sys_exit_code = 1
                        captured_stderr.write(f"\nSystemExit: {code_val}\n")

            if sys_exit_code != 0:
                _send_payload({
                    "success": False,
                    "returncode": sys_exit_code,
                    "stdout": captured_stdout.getvalue(),
                    "stderr": captured_stderr.getvalue(),
                    "error": f"SystemExit({sys_exit_code})",
                    "error_kind": "runtime",
                    "results": {},
                })
                return

            raw_results = {k: v for k, v in exec_globals.items() if not k.startswith("__") and k not in context}
            for alias_name, source_var in (runtime_aliases or {}).items():
                if source_var in raw_results:
                    raw_results[alias_name] = raw_results[source_var]

            extracted_results = {k: _ipc_safe(v) for k, v in raw_results.items()}

            worker_egress: Dict[str, str] = {}
            worker_egress_bytes: Dict[str, bytes] = {}
            for raw_ep in egress_paths or ():
                ep_s = str(raw_ep or "").strip()
                if not ep_s:
                    continue
                ep_cand = (ephemeral_root_p / ep_s).resolve() if not Path(ep_s).is_absolute() else Path(ep_s).resolve()
                if not ep_cand.is_relative_to(ephemeral_root_p):
                    worker_egress[ep_s] = "outside_sandbox"
                elif ep_cand.exists():
                    sz = ep_cand.stat().st_size
                    worker_egress[ep_s] = "ok" if sz > 0 else "empty"
                    if capture_egress and ep_cand.is_file() and 0 < sz <= max_egress_bytes:
                        try:
                            worker_egress_bytes[ep_s] = ep_cand.read_bytes()
                        except Exception as read_err:
                            logger.debug("[SANDBOX] Egress capture skipped for %s: %s", ep_s, read_err)
                else:
                    worker_egress[ep_s] = "missing"

            _send_payload({
                "success": True,
                "returncode": 0,
                "stdout": captured_stdout.getvalue(),
                "stderr": captured_stderr.getvalue(),
                "error": None,
                "error_kind": None,
                "results": extracted_results,
                "egress": worker_egress,
                "egress_bytes": worker_egress_bytes,
            })

        except SecurityViolationError as sec_err:
            denials_u = list(dict.fromkeys(locals().get("policy_denials") or ()))
            meta_sec = _build_exception_meta(sec_err, locals().get("parsed_ast"), is_security_policy=True)
            if denials_u:
                meta_sec["policy_denials"] = denials_u
            _send_payload({
                "success": False,
                "returncode": 1,
                "stdout": captured_stdout.getvalue(),
                "stderr": captured_stderr.getvalue(),
                "error": f"SecurityViolation: {sec_err}",
                "error_kind": "security",
                "confinement": True,
                "exception_meta": meta_sec,
                "results": {},
            })
        except MemoryError as mem_err:
            _send_payload({
                "success": False,
                "returncode": 1,
                "stdout": captured_stdout.getvalue(),
                "stderr": captured_stderr.getvalue(),
                "error": f"MemoryError: Sandbox exceeded RLIMIT_AS ({max_memory_mb} MB): {mem_err}",
                "error_kind": "memory",
                "exception_meta": _build_exception_meta(mem_err, locals().get("parsed_ast")),
                "results": {},
            })
        except Exception as exc:
            denials_u = list(dict.fromkeys(locals().get("policy_denials") or ()))
            has_policy_denial = bool(denials_u)
            meta_exc = _build_exception_meta(
                exc,
                locals().get("parsed_ast"),
                exec_globals=locals().get("exec_globals"),
                is_security_policy=has_policy_denial,
            )
            if has_policy_denial:
                meta_exc["policy_denials"] = denials_u
            _send_payload({
                "success": False,
                "returncode": 1,
                "stdout": captured_stdout.getvalue(),
                "stderr": captured_stderr.getvalue(),
                "error": f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                "error_kind": "security" if has_policy_denial else "runtime",
                "confinement": has_policy_denial,
                "exception_meta": meta_exc,
                "results": {},
            })
        finally:
            if orig_builtins_open is not None:
                builtins.open = orig_builtins_open
            if orig_io_open is not None:
                _io.open = orig_io_open
            if orig_cio_open is not None:
                _c_io.open = orig_cio_open
            try:
                os.chdir(orig_cwd)
            except OSError:
                pass


class GEVRSandbox:
    """
    Hardened execution sandbox with strict process isolation, POSIX resource limits,
    network/filesystem confinement, timeout enforcement, and declarative runtime setups.
    """

    def __init__(
        self,
        default_timeout: float = 30.0,
        max_memory_mb: Optional[int] = None,
        max_cpu_seconds: Optional[int] = None,
        allowed_capabilities: Optional[Set[str]] = None,
        asset_dirs: Optional[List[Union[str, Path]]] = None,
    ) -> None:
        self.default_timeout = float(
            os.environ.get(
                "STRATA_SANDBOX_TIMEOUT",
                settings.sandbox_timeout if settings else default_timeout,
            )
        )
        self.max_memory_mb = int(
            max_memory_mb
            if max_memory_mb is not None
            else (settings.sandbox_max_memory_mb if settings else 8192)
        )
        self.max_cpu_seconds = int(
            max_cpu_seconds
            if max_cpu_seconds is not None
            else (settings.sandbox_max_cpu_seconds if settings else 30)
        )
        self.allowed_capabilities = set(allowed_capabilities or set())
        self.asset_dirs: List[Path] = []
        for raw_dir in (asset_dirs or ()):
            try:
                resolved_dir = Path(raw_dir).resolve()
                if resolved_dir not in self.asset_dirs:
                    self.asset_dirs.append(resolved_dir)
            except (OSError, ValueError):
                pass
        warmup_sandbox_async()

    def execute(
        self,
        code: str,
        context: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        input_assets: Optional[List[str]] = None,
        egress_paths: Optional[List[str]] = None,
        runtime_aliases: Optional[Dict[str, str]] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Execute code in a resource- and filesystem-confined worker process."""
        be_sb = get_active_language_backend()
        if getattr(be_sb, "spec", None) is not None and not be_sb.is_python_ast:
            ok_sb, err_sb = be_sb.validate_syntax(code, allow_placeholders=False)
            if not ok_sb:
                return {
                    "success": False,
                    "skipped": False,
                    "status": "SYNTAX_ERROR",
                    "returncode": 1,
                    "stdout": "",
                    "stderr": str(err_sb or "Syntax validation failed"),
                    "error": str(err_sb or "Syntax validation failed"),
                    "error_kind": "syntax",
                    "extrinsic": False,
                }
            return {
                "success": False,
                "skipped": True,
                "status": "SKIPPED",
                "returncode": -1,
                "stdout": "",
                "stderr": "",
                "error": f"SKIPPED: non-Python runtime '{be_sb.runtime}' sandbox execution not configured",
                "error_kind": None,
                "extrinsic": False,
            }

        egress_set: Set[str] = {str(p).strip() for p in (egress_paths or []) if p}
        staged_inputs: List[Union[str, Tuple[str, str]]] = []
        seen_input_names: Set[str] = set()
        missing_inputs: List[str] = []

        for raw_asset in (input_assets or ()):
            s = str(raw_asset or "").strip()
            if not s or "://" in s or os.path.isabs(s) or s in egress_set:
                continue
            rel_parts = Path(s).parts
            if ".." in rel_parts:
                continue
            if os.path.isfile(s) or os.path.isfile(os.path.abspath(s)):
                if s not in seen_input_names:
                    seen_input_names.add(s)
                    staged_inputs.append(s)
                continue
            matched_src: Optional[Path] = None
            for asset_dir in self.asset_dirs:
                cand = (asset_dir / s).resolve()
                if cand.is_file() and cand.is_relative_to(asset_dir):
                    matched_src = cand
                    break
            if matched_src is not None:
                if s not in seen_input_names:
                    seen_input_names.add(s)
                    staged_inputs.append((str(matched_src), s))
            elif s not in missing_inputs:
                missing_inputs.append(s)

        if missing_inputs:
            missing_file = missing_inputs[0]
            return {
                "success": False,
                "skipped": True,
                "status": "SKIPPED",
                "returncode": -1,
                "stdout": "",
                "stderr": "",
                "error": f"SKIPPED: input '{missing_file}' not provided",
                "error_kind": None,
                "extrinsic": False,
                "results": {},
                "egress": {},
                "egress_bytes": {},
            }

        exec_timeout = timeout if timeout is not None else self.default_timeout
        context = context or {}

        smoke_test = bool(kwargs.get("smoke_test", False))
        capture_egress = bool(kwargs.get("capture_egress", False))
        max_egress_bytes = int(kwargs.get("max_egress_bytes", 4 * 1024 * 1024))
        runtime_setups = list(kwargs["runtime_setups"]) if kwargs.get("runtime_setups") is not None else None
        mem_limit = int(kwargs.get("max_memory_mb", self.max_memory_mb))
        cpu_limit = int(kwargs.get("max_cpu_seconds", max(int(exec_timeout) + 2, self.max_cpu_seconds)))
        allowed_caps = kwargs.get("allowed_capabilities")
        if allowed_caps is None:
            allowed_caps = self.allowed_capabilities
        allowed_caps_list = list(allowed_caps) if isinstance(allowed_caps, (set, list, tuple)) else []
        if not allowed_caps_list and "STRATA_ALLOWED_CAPABILITIES" in os.environ:
            allowed_caps_list = [c.strip() for c in os.environ["STRATA_ALLOWED_CAPABILITIES"].split(",") if c.strip()]

        payload: Optional[Dict[str, Any]] = None
        timed_out = False
        exitcode: int = 1
        dispatched_zygote = False

        if _should_use_sandbox_zygote():
            worker_args = (
                code,
                context,
                dict(runtime_aliases or {}),
                smoke_test,
                list(egress_set),
                mem_limit,
                cpu_limit,
                allowed_caps_list,
                staged_inputs,
                capture_egress,
                max_egress_bytes,
                runtime_setups,
            )
            z_payload, z_exit, z_to, z_err = _SANDBOX_ZYGOTE_MANAGER.run_job(worker_args, exec_timeout)
            if z_err is None:
                payload, exitcode, timed_out = z_payload, z_exit, z_to
                dispatched_zygote = True
            else:
                logger.debug("[SANDBOX] Zygote dispatch fell back to mp context: %s", z_err)

        if not dispatched_zygote:
            ctx = _get_sandbox_mp_context()
            parent_conn, child_conn = ctx.Pipe(duplex=False)
            worker = ctx.Process(
                target=_sandbox_worker_exec,
                args=(
                    code,
                    context,
                    dict(runtime_aliases or {}),
                    _BytesResultConn(child_conn),
                    smoke_test,
                    list(egress_set),
                    mem_limit,
                    cpu_limit,
                    allowed_caps_list,
                    staged_inputs,
                    capture_egress,
                    max_egress_bytes,
                    runtime_setups,
                ),
                daemon=True,
            )

            worker.start()
            try:
                child_conn.close()
            except OSError:
                pass

            deadline = time.monotonic() + max(float(exec_timeout), 0.05)
            try:
                remaining = max(0.05, deadline - time.monotonic())
                if parent_conn.poll(timeout=remaining):
                    raw_payload = parent_conn.recv_bytes(_MAX_IPC_FRAME_BYTES)
                    payload = _decode_ipc_json_bytes(raw_payload)
                else:
                    timed_out = True
            except (EOFError, BrokenPipeError, ConnectionResetError):
                payload = None
            except (OSError, ValueError) as recv_err:
                logger.warning("[SANDBOX] Result reception failed: %s", recv_err)
                payload = None
            finally:
                try:
                    parent_conn.close()
                except OSError:
                    pass

            if payload is None and worker.is_alive():
                timed_out = True
                worker.terminate()
                worker.join(timeout=0.5)
                if worker.is_alive():
                    try:
                        if hasattr(signal, "SIGKILL"):
                            os.kill(worker.pid, signal.SIGKILL)
                        else:
                            worker.kill()
                    except ProcessLookupError:
                        pass
                    worker.join()

            if payload is not None:
                worker.join(timeout=1.0)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=0.5)
            exitcode = worker.exitcode if worker.exitcode is not None else 1

        envelope: Dict[str, Any] = {
            "success": False,
            "returncode": exitcode,
            "stdout": "",
            "stderr": "",
            "error": "",
            "error_kind": None,
            "exception_meta": {},
            "extrinsic": False,
            "results": {},
            "egress": {},
            "egress_bytes": {},
            "isolation_tier": "rlimit_process_isolated",
            "kernel_enforcements": [],
        }

        if timed_out:
            envelope["error"] = f"Execution timed out after {exec_timeout} seconds."
            envelope["error_kind"] = "timeout"
            return envelope

        if payload is None:
            envelope["error"] = "Execution worker terminated abruptly without returning a result."
            envelope["error_kind"] = "runtime"
            envelope["extrinsic"] = True
            return envelope

        envelope["success"] = bool(payload.get("success", False))
        envelope["returncode"] = int(payload.get("returncode", 0) or 0)
        envelope["stdout"] = str(payload.get("stdout", "") or "")
        envelope["stderr"] = str(payload.get("stderr", "") or "")
        envelope["error"] = str(payload.get("error", "") or "")
        envelope["error_kind"] = payload.get("error_kind") or (None if envelope["success"] else "runtime")
        envelope["confinement"] = bool(payload.get("confinement", False))
        envelope["exception_meta"] = dict(payload.get("exception_meta") or {})
        envelope["results"] = dict(payload.get("results", {}) or {})
        envelope["egress_bytes"] = dict(payload.get("egress_bytes") or {})
        envelope["isolation_tier"] = str(payload.get("isolation_tier") or "rlimit_process_isolated")
        envelope["kernel_enforcements"] = list(payload.get("kernel_enforcements") or [])

        exc_meta = envelope["exception_meta"]
        if exc_meta:
            mro_names = set(exc_meta.get("mro") or ())
            if exc_meta.get("type_name"):
                mro_names.add(str(exc_meta["type_name"]))
            errno_v = exc_meta.get("errno")
            envelope["extrinsic"] = bool(
                envelope["confinement"]
                or bool(exc_meta.get("is_security_policy", False))
                or (mro_names & _EXTRINSIC_MRO_NAMES)
                or (isinstance(errno_v, int) and errno_v in _EXTRINSIC_ERRNOS)
            )
        elif envelope["confinement"]:
            envelope["extrinsic"] = True
        elif envelope["error"]:
            exc_head = str(envelope["error"]).strip().splitlines()[0].split(":", 1)[0].strip()
            envelope["extrinsic"] = exc_head in _EXTRINSIC_MRO_NAMES

        payload_egress = payload.get("egress") or {}
        if egress_paths:
            egress_verification = {
                str(raw_p).strip(): payload_egress.get(str(raw_p).strip(), "missing")
                for raw_p in egress_paths
                if str(raw_p or "").strip()
            }
        else:
            egress_verification = {}
        envelope["egress"] = egress_verification
        if egress_verification:
            bad = {p: v for p, v in egress_verification.items() if v != "ok"}
            if bad:
                envelope["success"] = False
                if envelope["error_kind"] is None:
                    envelope["error_kind"] = "egress"
                detail = "; ".join(f"{p}: {v}" for p, v in sorted(bad.items()))
                envelope["error"] = (envelope["error"] + "\n" if envelope["error"] else "") + f"Egress verification failed: {detail}"
                envelope["extrinsic"] = True

        return envelope
