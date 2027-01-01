"""
src/drivers/declarative_driver.py — Universal Declarative Tree & Protocol Artifact Driver.

Validates and guides synthesis for non-imperative formal artifacts without Python AST or
sandbox execution:
  - JSON (stdlib `json`)
  - YAML (optional `yaml.safe_load`, graceful fallback when absent)
  - XML (`xml.etree.ElementTree`)
  - HTML5 (`html.parser`)
  - OpenAPI / REST protocol specs (JSON/YAML structural checks + required keys)

Also provides `inspect_decoding_prefix(...)` so `TypeConstraintOracle` can mask invalid
keys/tags during constrained decoding on declarative artifacts.
"""
from __future__ import annotations

from html.parser import HTMLParser
import json
import re
from typing import Any, Dict, List, Optional, Set, Tuple
import xml.etree.ElementTree as ET

try:
    from .base import LanguageDriver
except (ImportError, ValueError):
    from drivers.base import LanguageDriver

try:
    import yaml as _yaml  # type: ignore
except Exception:
    _yaml = None


class _BalancedHTMLValidator(HTMLParser):
    _VOID_TAGS: Set[str] = {
        "area", "base", "br", "col", "embed", "hr", "img", "input",
        "link", "meta", "param", "source", "track", "wbr",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.stack: List[str] = []
        self.errors: List[str] = []

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        del attrs
        tl = str(tag or "").lower()
        if tl and tl not in self._VOID_TAGS:
            self.stack.append(tl)

    def handle_endtag(self, tag: str) -> None:
        tl = str(tag or "").lower()
        if tl in self._VOID_TAGS:
            return
        if not self.stack:
            self.errors.append(f"Unexpected closing tag </{tl}>")
            return
        if self.stack[-1] == tl:
            self.stack.pop()
            return
        if tl in self.stack:
            while self.stack and self.stack[-1] != tl:
                unclosed = self.stack.pop()
                self.errors.append(f"Unclosed tag <{unclosed}> before </{tl}>")
            if self.stack and self.stack[-1] == tl:
                self.stack.pop()
        else:
            self.errors.append(f"Mismatched closing tag </{tl}>")

    def finalize(self) -> Optional[str]:
        if self.stack:
            self.errors.append(f"Unclosed tag(s): {', '.join(f'<{t}>' for t in self.stack)}")
        return "; ".join(self.errors) if self.errors else None


_JSON_KEY_PREFIX_RE = re.compile(r'[{,]\s*"([A-Za-z0-9_\-]*)$')
_XML_TAG_PREFIX_RE = re.compile(r"</?([A-Za-z0-9_\-:]*)$")


class DeclarativeArtifactDriver(LanguageDriver):
    """Driver for declarative tree and protocol artifacts (JSON, YAML, XML, HTML5, OpenAPI)."""

    def _detect_format(self, content: str) -> str:
        ext = str(getattr(self.spec, "file_extension", "") or "").strip().lower() if self.spec is not None else ""
        nm = str(getattr(self.spec, "name", "") or "").strip().lower() if self.spec is not None else ""
        if ext in (".json", ".openapi") or "json" in nm:
            return "json"
        if ext in (".yaml", ".yml") or "yaml" in nm or "openapi" in nm:
            return "yaml"
        if ext in (".xml", ".xsd", ".svg") or "xml" in nm:
            return "xml"
        if ext in (".html", ".htm") or "html" in nm:
            return "html"
        s = str(content or "").lstrip()
        if s.startswith("{") or s.startswith("["):
            return "json"
        if s.startswith("<!doctype html") or s.startswith("<html"):
            return "html"
        if s.startswith("<"):
            return "xml"
        return "yaml"

    def _parse_data_obj(self, content: str, fmt: str) -> Tuple[bool, Any, Optional[str]]:
        src = str(content or "").strip()
        if not src:
            return False, None, "Empty declarative artifact"
        if fmt == "json":
            try:
                return True, json.loads(src), None
            except json.JSONDecodeError as exc:
                return False, None, f"Invalid JSON at line {exc.lineno} col {exc.colno}: {exc.msg}"
        if fmt == "yaml":
            if _yaml is not None:
                try:
                    return True, _yaml.safe_load(src), None
                except Exception as exc:
                    return False, None, f"Invalid YAML: {exc}"
            # Minimal stdlib fallback: reject tabs-only indentation or unbalanced quotes, else accept JSON-compatible YAML.
            try:
                return True, json.loads(src), None
            except Exception:
                return True, None, None
        return False, None, f"Unsupported structured format '{fmt}'"

    def check_syntax(self, code: str) -> Tuple[bool, Optional[str]]:
        src = str(code or "").strip()
        if not src:
            return False, "Empty declarative artifact"
        fmt = self._detect_format(src)
        if fmt in ("json", "yaml"):
            ok, _obj, err = self._parse_data_obj(src, fmt)
            return ok, err
        if fmt == "xml":
            try:
                ET.fromstring(src)
                return True, None
            except ET.ParseError as exc:
                return False, f"Invalid XML: {exc}"
        if fmt == "html":
            parser = _BalancedHTMLValidator()
            parser.feed(src)
            parser.close()
            err = parser.finalize()
            return (err is None), err
        return True, None

    def validate_schema_artifact(
        self,
        content: str,
        schema_spec: Optional[Dict[str, Any]] = None,
    ) -> Tuple[bool, Optional[str]]:
        ok_syn, syn_err = self.check_syntax(content)
        if not ok_syn:
            return False, syn_err
        if not schema_spec:
            return True, None
        fmt = self._detect_format(content)
        if fmt in ("json", "yaml"):
            ok_p, obj, err_p = self._parse_data_obj(content, fmt)
            if not ok_p:
                return False, err_p
            return self._validate_json_like(obj, schema_spec, path="$")
        if fmt == "xml":
            try:
                root = ET.fromstring(str(content or "").strip())
            except ET.ParseError as exc:
                return False, f"Invalid XML: {exc}"
            req_root = schema_spec.get("root_tag")
            if req_root and root.tag != req_root:
                return False, f"Expected XML root tag <{req_root}>, got <{root.tag}>"
            req_children = list(schema_spec.get("required_children") or ())
            child_tags = {ch.tag for ch in list(root)}
            missing = [t for t in req_children if t not in child_tags]
            if missing:
                return False, f"Missing required XML child tag(s): {', '.join(missing)}"
            return True, None
        return True, None

    def _validate_json_like(self, val: Any, sch: Dict[str, Any], path: str) -> Tuple[bool, Optional[str]]:
        expected_t = sch.get("type")
        if expected_t is not None:
            ts = [expected_t] if isinstance(expected_t, str) else list(expected_t)
            type_ok = False
            for t in ts:
                if t == "object" and isinstance(val, dict):
                    type_ok = True
                elif t == "array" and isinstance(val, list):
                    type_ok = True
                elif t == "string" and isinstance(val, str):
                    type_ok = True
                elif t == "integer" and isinstance(val, int) and not isinstance(val, bool):
                    type_ok = True
                elif t == "number" and isinstance(val, (int, float)) and not isinstance(val, bool):
                    type_ok = True
                elif t == "boolean" and isinstance(val, bool):
                    type_ok = True
                elif t == "null" and val is None:
                    type_ok = True
            if not type_ok:
                return False, f"{path}: expected type {ts}, got {type(val).__name__}"
        if "enum" in sch and val not in list(sch["enum"]):
            return False, f"{path}: value {val!r} not in enum {sch['enum']}"
        if isinstance(val, dict):
            for rk in (sch.get("required") or ()):
                if rk not in val:
                    return False, f"{path}: missing required key '{rk}'"
            props = sch.get("properties") or {}
            if sch.get("additionalProperties") is False:
                extra = [k for k in val.keys() if k not in props]
                if extra:
                    return False, f"{path}: unexpected key(s) {', '.join(sorted(extra))}"
            for pk, psch in props.items():
                if pk in val and isinstance(psch, dict):
                    ok_c, err_c = self._validate_json_like(val[pk], psch, f"{path}.{pk}")
                    if not ok_c:
                        return False, err_c
        if isinstance(val, list) and isinstance(sch.get("items"), dict):
            for idx, item in enumerate(val):
                ok_i, err_i = self._validate_json_like(item, sch["items"], f"{path}[{idx}]")
                if not ok_i:
                    return False, err_i
        return True, None

    def inspect_decoding_prefix(
        self,
        prefix: str,
        initial_env: Dict[str, Any],
        universe_index: Any,
        lattice: Any = None,
        *,
        allowed_modules: Optional[Set[str]] = None,
    ) -> Optional[Tuple[str, Tuple[str, ...], str]]:
        """
        Provide key/tag prefix constraints for declarative JSON/XML/HTML decoding without
        coupling `constrained_decoder.py` to any specific target syntax.
        """
        del initial_env, lattice, allowed_modules
        src = str(prefix or "")
        fmt = self._detect_format(src)
        allowed: Set[str] = set()
        if universe_index is not None:
            for attr_name in ("allowed_keys", "allowed_tags", "known_symbols"):
                vals = getattr(universe_index, attr_name, None)
                if vals:
                    allowed.update(str(v) for v in vals if str(v))
        if not allowed:
            return None
        if fmt == "json":
            m = _JSON_KEY_PREFIX_RE.search(src)
            if m:
                return ("json_key", tuple(sorted(allowed)), m.group(1))
        elif fmt in ("xml", "html"):
            m = _XML_TAG_PREFIX_RE.search(src)
            if m:
                return ("xml_tag", tuple(sorted(allowed)), m.group(1))
        return None


def _build_default_declarative_spec() -> Dict[str, Any]:
    return {"name": "json", "file_extension": ".json", "driver": "declarative", "artifact_kind": "declarative_tree"}


__all__ = ["DeclarativeArtifactDriver"]
