"""
src/artifact_bundle.py — Universal Multi-File Artifact Bundle & Interface Linker.

Represents single-file and multi-file formal artifacts uniformly across imperative
languages (Python, Rust, C/C++, Java, C#), reactive UI frameworks (React/TSX, Flutter,
Angular), declarative trees (JSON, YAML, XML, HTML5, SQL), and protocol specs
(OpenAPI/REST, AsyncAPI, gRPC/Protobuf).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

try:
    from .coercion_graph import ObjectSignature
except (ImportError, ValueError):
    from coercion_graph import ObjectSignature


@dataclass
class ArtifactFile:
    """Single file within a typed multi-file `ArtifactBundle`."""

    path: str
    content: str
    language: str = ""
    exports: Dict[str, ObjectSignature] = field(default_factory=dict)
    imports: Dict[str, ObjectSignature] = field(default_factory=dict)
    depends_on: Tuple[str, ...] = ()


@dataclass
class ArtifactBundle:
    """Typed multi-file artifact bundle forming a module-level SMC DAG."""

    files: Dict[str, ArtifactFile] = field(default_factory=dict)
    entry_point: str = ""
    artifact_kind: str = "imperative"

    @property
    def single_file_view(self) -> str:
        """Return entry file content when present, or a deterministic concatenated view."""
        if self.entry_point and self.entry_point in self.files:
            return self.files[self.entry_point].content
        if len(self.files) == 1:
            return next(iter(self.files.values())).content
        parts: List[str] = []
        for path in sorted(self.files.keys()):
            parts.append(f"// FILE: {path}\n{self.files[path].content}")
        return "\n\n".join(parts)

    def detect_import_cycles(self) -> List[str]:
        """Detect cycles in `depends_on` edges via DFS."""
        state: Dict[str, int] = {}
        cycles: List[str] = []

        def _dfs(node: str, trail: List[str]) -> None:
            st = state.get(node, 0)
            if st == 2:
                return
            if st == 1:
                cycles.append("Cycle in artifact bundle: " + " -> ".join(trail + [node]))
                return
            state[node] = 1
            f_obj = self.files.get(node)
            if f_obj is not None:
                for dep in f_obj.depends_on:
                    if dep in self.files:
                        _dfs(dep, trail + [node])
            state[node] = 2

        for p in sorted(self.files.keys()):
            if state.get(p, 0) == 0:
                _dfs(p, [])
        return cycles

    def validate_cross_file_interfaces(self, lattice: Optional[Any] = None) -> Tuple[bool, List[str]]:
        """
        Verify:
          1. No circular `depends_on` edges between bundle files.
          2. Every dependency listed in `depends_on` exists in `files`.
          3. Every imported symbol exists in at least one dependency's `exports`
             (or another bundle file's `exports` when `depends_on` is empty)
             with a subtype-compatible carrier (`exported <: imported`).
        """
        errors: List[str] = []
        errors.extend(self.detect_import_cycles())

        for path, f_obj in sorted(self.files.items()):
            for dep in f_obj.depends_on:
                if dep not in self.files:
                    errors.append(f"{path}: missing dependency file '{dep}'")

            export_pool: Dict[str, ObjectSignature] = {}
            dep_targets = [self.files[d] for d in f_obj.depends_on if d in self.files]
            if not dep_targets and f_obj.imports:
                dep_targets = [other for op, other in self.files.items() if op != path]
            for dep_f in dep_targets:
                for sym, esig in dep_f.exports.items():
                    export_pool.setdefault(sym, esig)

            for sym, isig in sorted(f_obj.imports.items()):
                if sym not in export_pool:
                    errors.append(f"{path}: unresolved import '{sym}'")
                    continue
                esig = export_pool[sym]
                if lattice is not None and hasattr(lattice, "is_subtype"):
                    ec = str(getattr(esig, "carrier", "any") or "any")
                    ic = str(getattr(isig, "carrier", "any") or "any")
                    if ic.lower() != "any" and not lattice.is_subtype(ec, ic):
                        errors.append(
                            f"{path}: incompatible import '{sym}' (exported '{ec}', expected '{ic}')"
                        )

        return (len(errors) == 0), errors

    @classmethod
    def from_single_file(
        cls,
        content: str,
        *,
        path: str = "main",
        language: str = "",
        artifact_kind: str = "imperative",
    ) -> "ArtifactBundle":
        af = ArtifactFile(path=path, content=content, language=language)
        return cls(files={path: af}, entry_point=path, artifact_kind=artifact_kind)

    def referenced_paths(self) -> Set[str]:
        return set(self.files.keys())


__all__ = ["ArtifactBundle", "ArtifactFile"]
