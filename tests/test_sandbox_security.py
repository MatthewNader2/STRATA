"""Red-team security tests for STRATA Phase 6 OS-confined sandbox, JSON IPC, schema_provider, and ExternalCommandDriver."""
from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import struct
import sys
from types import SimpleNamespace

import pytest

from config import StrataSettings, settings
from drivers.external_driver import ExternalCommandDriver
import drivers.python.gevr_sandbox as sb_mod
from drivers.python.gevr_sandbox import GEVRSandbox, _MAX_IPC_FRAME_BYTES, _recv_framed_fd
from drivers.python.security_policy import SecurityPolicy
from inference import resolve_trust_remote_code
from schema_provider import probe_local_asset_schema


@pytest.mark.parametrize("zygote", ["1", "0"])
def test_redteam_pickle_rce_blocked_via_json_ipc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, zygote: str) -> None:
    monkeypatch.setenv("STRATA_SANDBOX_ZYGOTE", zygote)
    marker = tmp_path / "pwned_pickle.txt"
    sb = GEVRSandbox(default_timeout=5.0, allowed_capabilities=set())

    code = (
        "class Trap:\n"
        "    def __reduce__(self):\n"
        f"        return (open, ({str(marker)!r}, 'w'))\n"
        "trap = Trap()\n"
        "x = 42\n"
    )
    res = sb.execute(code)
    assert res["success"] is True, res
    assert res["results"]["x"] == 42
    assert res["results"]["trap"] == "<unserializable:Trap>"
    assert not marker.exists()


def test_redteam_oversized_ipc_frame_rejected() -> None:
    r_fd, w_fd = os.pipe()
    try:
        os.write(w_fd, struct.pack("!Q", _MAX_IPC_FRAME_BYTES + 1))
        os.close(w_fd)
        w_fd = -1
        payload, timed_out = _recv_framed_fd(r_fd, 1.0)
        assert payload is None
        assert timed_out is False
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_redteam_getattr_alias_and_blocked_modules_and_os_proxy() -> None:
    sb = GEVRSandbox(default_timeout=5.0, allowed_capabilities=set())
    attacks = (
        "g = getattr\nx = g((), '__class__')",
        "import posixpath\nx = posixpath.join('a', 'b')",
        "import timeit\nx = timeit.timeit('1+1', number=1)",
        "import runpy\nx = 1",
        "import signal\nx = 1",
        "import os\nfd = os.open('/etc/hostname', 0)",
        "import os\nos.posix_spawn('/bin/true', ['true'], {})",
    )
    for snippet in attacks:
        res = sb.execute(snippet)
        assert not res["success"], f"Expected failure for: {snippet}"
        assert res["error_kind"] == "security", (snippet, res)

    # Default-deny import allowlist on SecurityPolicy.
    pol = SecurityPolicy(allowed_modules={"math"})
    assert pol.is_module_allowed("math")[0] is True
    assert pol.is_module_allowed("json")[0] is False
    assert pol.is_module_allowed("subprocess")[0] is False


def test_redteam_env_stripped_and_cwd_and_proc_self_denied(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("TOP_SECRET_HOST_DATA", encoding="utf-8")
    monkeypatch.setenv("STRATA_REDTEAM_SECRET", "top_secret_999")
    monkeypatch.chdir(tmp_path)

    sb = GEVRSandbox(default_timeout=5.0, allowed_capabilities=set())
    res_env = sb.execute("import os\nval = os.environ.get('STRATA_REDTEAM_SECRET')\n")
    assert res_env["success"] is True, res_env
    assert res_env["results"]["val"] is None
    if sys.platform.startswith("linux"):
        assert res_env["isolation_tier"] == "os_kernel_confined"
        assert res_env["kernel_enforcements"]

    # Relative path inside ephemeral chdir does not exist at all (FileNotFoundError),
    # while absolute host paths, /proc/self/environ, and /etc/hostname are denied as security violations.
    res_rel = sb.execute("data = open('host_secret.txt').read()\n")
    assert not res_rel["success"]
    assert "FileNotFoundError" in res_rel["error"] or res_rel["error_kind"] == "security"

    for target_path in (str(secret_file), "/proc/self/environ", "/etc/hostname"):
        res_rd = sb.execute(f"data = open({target_path!r}).read()\n")
        assert not res_rd["success"], f"Should deny reading {target_path}"
        assert res_rd["error_kind"] == "security", (target_path, res_rd)


def test_redteam_c_extension_filesystem_and_network_confined_by_kernel(tmp_path: Path) -> None:
    probe_db = tmp_path / "strata_escape_probe.db"
    sb = GEVRSandbox(default_timeout=5.0, allowed_capabilities=set())

    res_sq = sb.execute(f"import sqlite3\nc = sqlite3.connect({str(probe_db)!r})\nc.execute('CREATE TABLE t(a INT)')\n")
    assert not res_sq["success"]
    assert not probe_db.exists()

    res_net = sb.execute("import urllib.request\nurllib.request.urlopen('http://127.0.0.1:1', timeout=0.5)\n")
    assert not res_net["success"]
    assert res_net["error_kind"] == "security"


def test_redteam_schema_provider_root_confinement_and_sqlite_uri_escaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _StubLattice:
        def resolve_path_formats(self, _p: str):
            return [
                SimpleNamespace(
                    schema_probe=SimpleNamespace(kind="sqlite_catalog", property_name="tables")
                )
            ]

    lat = _StubLattice()
    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.chdir(ws)

    # Absolute path outside cwd/workspace must return {}.
    assert probe_local_asset_schema("/etc/passwd", workspace_root=None, lattice=lat) == {}

    # Symlink inside workspace pointing outside workspace must return {}.
    outside_db = tmp_path / "outside.db"
    with sqlite3.connect(str(outside_db)) as conn:
        conn.execute("CREATE TABLE secret (k TEXT)")
    sym = ws / "link.db"
    sym.symlink_to(outside_db)
    assert probe_local_asset_schema(str(sym), workspace_root=str(ws), lattice=lat) == {}

    # Weird filename containing URI metacharacters `?mode=rwc#` must open read-only safely.
    weird_name = "data?mode=rwc#frag.db"
    weird_db = ws / weird_name
    with sqlite3.connect(str(weird_db)) as conn:
        conn.execute("CREATE TABLE items (id INT)")
    probed = probe_local_asset_schema(weird_name, workspace_root=str(ws), lattice=lat)
    assert probed == {"tables": ("items",)}
    assert not (ws / "data").exists()


def test_redteam_external_driver_blocks_arbitrary_binary_and_bad_ext(tmp_path: Path) -> None:
    marker = tmp_path / "pwned_ext.txt"
    for bad_cmd in (["sh", "-c", f"touch {marker}"], ["/bin/bash", "-c", f"touch {marker}"]):
        spec = SimpleNamespace(
            language="custom",
            syntax_check_cmd=bad_cmd,
            file_extension="/../../evil",
            forbidden_constructs=[],
            forbidden_identifiers=[],
        )
        drv = ExternalCommandDriver(spec)
        ok, err = drv.check_syntax("let x = 1;")
        assert not ok
        assert err and ("allowlist" in err.lower() or "bare" in err.lower())
        assert not marker.exists()

    # Check source contains no pickle import.
    sb_src = Path(sb_mod.__file__).read_text(encoding="utf-8")
    assert "import pickle" not in sb_src


def test_allow_local_custom_model_code_defaults_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert StrataSettings().allow_local_custom_model_code is False
    models_root = tmp_path / "models"
    custom_dir = models_root / "embeddings" / "custom_mod"
    custom_dir.mkdir(parents=True)
    (custom_dir / "config.json").write_text('{"auto_map": {"AutoModel": "m.C"}}', encoding="utf-8")
    monkeypatch.setattr(settings, "allow_remote_model_code", False)
    monkeypatch.setattr(settings, "allow_local_custom_model_code", False)
    with pytest.raises(PermissionError):
        resolve_trust_remote_code(str(custom_dir))
