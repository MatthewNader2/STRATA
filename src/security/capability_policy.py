"""Policy-scoped capability grants for STRATA sandboxes and elaborators."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Set


@dataclass(frozen=True)
class CapabilityPolicy:
    """
    Explicit capability grant separating pure safe operations from ambient OS effects.

    In Core Paper Mode (`default_paper_strict`), only pure bounded CSPRNG randomness
    (`os.urandom` <= 1 MiB) is granted; ambient filesystem reads, subprocesses, and
    dynamic `getattr` remain strictly denied.
    """

    allow_csprng: bool = True
    allow_read_only_fs: bool = False
    allow_subprocess: bool = False
    allow_dynamic_getattr: bool = False
    max_csprng_bytes: int = 1_048_576

    @classmethod
    def default_paper_strict(cls) -> "CapabilityPolicy":
        return cls(
            allow_csprng=True,
            allow_read_only_fs=False,
            allow_subprocess=False,
            allow_dynamic_getattr=False,
        )

    @classmethod
    def software_tool_scoped(cls, *, allow_read_only_fs: bool = False) -> "CapabilityPolicy":
        return cls(
            allow_csprng=True,
            allow_read_only_fs=bool(allow_read_only_fs),
            allow_subprocess=False,
            allow_dynamic_getattr=False,
        )

    @classmethod
    def from_mode(cls, mode: str) -> "CapabilityPolicy":
        key = str(mode or "paper_strict").strip().lower()
        if key == "software_scoped":
            return cls.software_tool_scoped(allow_read_only_fs=True)
        return cls.default_paper_strict()

    def granted_names(self) -> Set[str]:
        out = set()
        if self.allow_csprng:
            out.add("csprng")
        if self.allow_read_only_fs:
            out.add("read_only_fs")
        if self.allow_subprocess:
            out.add("subprocess")
        if self.allow_dynamic_getattr:
            out.add("dynamic_getattr")
        return out


__all__ = ["CapabilityPolicy"]
