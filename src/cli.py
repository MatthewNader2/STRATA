"""
src/cli.py — Clean CLI & Interactive Studio for the unified STRATA synthesis engine.

Subcommands: compile, validate, audit, introspect, run, shell, verify-cert.
"""
from __future__ import annotations

import argparse
import cmd
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple, Union

SRC_DIR = str(Path(__file__).resolve().parent)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

try:
    from .coercion_graph import CarrierLattice, CoercionSubcategory
    from .config import (
        MODELS_DIR,
        PROFILE_SPECS,
        apply_strata_runtime_flags,
        register_strata_runtime_flags,
        resolve_profile_spec,
        settings,
    )
    from .drivers.python.gevr_sandbox import GEVRSandbox
    from .hardware import HardwareProfiler
    from .inference import ModelManager, select_optimal_embedder, select_optimal_llm
    from .language_backend import get_active_language_backend, get_language_backend
    from .log_config import get_logger
    from .profile_adapters import build_strata_pipeline_for_profile
    from .reranker import build_reranker, get_available_decision_models, get_available_rerankers
    from .schema import ModuleManifest, derive_value_class, get_attr
    from .universe_db import (
        COMPILER_SCHEMA_VERSION,
        CompiledUniverse,
        compute_modules_fingerprint,
        ensure_universe_compiled,
        init_sqlite_db,
        load_compiled_universe,
        record_modules_fingerprint,
    )
except (ImportError, ValueError):
    from coercion_graph import CarrierLattice, CoercionSubcategory
    from config import (
        MODELS_DIR,
        PROFILE_SPECS,
        apply_strata_runtime_flags,
        register_strata_runtime_flags,
        resolve_profile_spec,
        settings,
    )
    from drivers.python.gevr_sandbox import GEVRSandbox
    from hardware import HardwareProfiler
    from inference import ModelManager, select_optimal_embedder, select_optimal_llm
    from language_backend import get_active_language_backend, get_language_backend
    from log_config import get_logger
    from profile_adapters import build_strata_pipeline_for_profile
    from reranker import build_reranker, get_available_decision_models, get_available_rerankers
    from schema import ModuleManifest, derive_value_class, get_attr
    from universe_db import (
        COMPILER_SCHEMA_VERSION,
        CompiledUniverse,
        compute_modules_fingerprint,
        ensure_universe_compiled,
        init_sqlite_db,
        load_compiled_universe,
        record_modules_fingerprint,
    )

logger = get_logger("cli")
console = Console()

DEFAULT_SANDBOX_TIMEOUT: float = float(os.environ.get("STRATA_SANDBOX_TIMEOUT", settings.sandbox_timeout))

QUICK_PROFILE_SHORTCUTS: Tuple[Tuple[str, str], ...] = tuple(
    sorted(
        ((spec.quick_shortcut, spec.code) for spec in PROFILE_SPECS.values() if spec.quick_shortcut),
        key=lambda kv: kv[0],
    )
)


def _parse_bool_flag(arg: str, current: bool) -> bool:
    try:
        from .utils import parse_bool_flag
    except (ImportError, ValueError):
        from utils import parse_bool_flag
    parsed = parse_bool_flag(arg, default=None)
    return (not current) if parsed is None else parsed


def _format_step_lines(steps: List[Any], indent: str = "") -> List[str]:
    lines: List[str] = []
    for idx, step in enumerate(steps, start=1):
        if step.kind in ("loop", "branch"):
            cond = f" ({step.condition})" if step.condition else ""
            lines.append(f"{indent}{idx}. [{step.kind.upper()}]{cond}")
            if step.body_steps:
                lines.extend(_format_step_lines(list(step.body_steps), indent + "  "))
            if step.else_steps:
                lines.append(f"{indent}  [ELSE]")
                lines.extend(_format_step_lines(list(step.else_steps), indent + "  "))
        else:
            tag = " [COERCION]" if step.is_coercion else ""
            lines.append(
                f"{indent}{idx}. {step.morphism_id}{tag} -> {step.output_var} "
                f"({step.codomain_sig.carrier}[{step.codomain_sig.typestate}])"
            )
    return lines


def cmd_compile(args: argparse.Namespace) -> None:
    """Compile canonical module manifests into SQLite schema v7."""
    modules_dir = getattr(args, "modules_dir", None) or getattr(args, "dir", "modules")
    out_db = getattr(args, "output", "modules/universe.db")
    module_filter = getattr(args, "modules", None) or None

    try:
        from tools.compile_universe import compile_database
    except ImportError:
        if ROOT_DIR not in sys.path:
            sys.path.insert(0, ROOT_DIR)
        from tools.compile_universe import compile_database

    init_sqlite_db(Path(out_db), clean=bool(getattr(args, "clean", False)))
    written = compile_database(output_db=str(out_db), module_filter=module_filter, modules_dir=modules_dir)
    if not module_filter:
        record_modules_fingerprint(Path(out_db), compute_modules_fingerprint(Path(modules_dir)))
    print(f"[*] Compilation Complete: {written} total verified morphisms compiled into '{out_db}'.")


def cmd_validate(args: argparse.Namespace) -> None:
    """Validate ModuleManifest and LanguageBackend syntax across a module JSON or compiled SQLite Schema v8 DB."""
    target_str = getattr(args, "db", None) or getattr(args, "target", "modules/universe.db")
    target_path = Path(target_str)
    if not target_path.exists():
        print(f"[!] Target file '{target_path}' does not exist!")
        sys.exit(1)

    if target_str.endswith(".json"):
        print(f"[*] Validating Module Manifest JSON '{target_path}'...")
        try:
            raw_data = json.loads(target_path.read_text(encoding="utf-8"))
            manifest = ModuleManifest.model_validate(raw_data)
        except Exception as exc:
            print(f"[X] JSON / Schema Validation Error: {exc}")
            sys.exit(1)

        backend = (
            get_language_backend(manifest.language_spec)
            if manifest.language_spec is not None
            else get_active_language_backend()
        )
        morphisms = list(manifest.morphisms)
        label = f"Module: {manifest.module}"
    else:
        print(f"[*] Validating SQLite v{COMPILER_SCHEMA_VERSION} Universe Database '{target_path}'...")
        try:
            compiled = load_compiled_universe(target_path, validate=True)
        except Exception as exc:
            print(f"[X] Database Validation Error: {exc}")
            sys.exit(1)
        backend = (
            get_language_backend(compiled.language_spec)
            if compiled.language_spec is not None
            else get_active_language_backend()
        )
        morphisms = list(compiled.morphisms)
        label = f"Schema v{compiled.schema_version}"

    mut_counts: Counter[str] = Counter()
    valid_count = 0
    failed_count = 0
    errors: List[str] = []

    for morphism in morphisms:
        mut = str(get_attr(morphism, "mutation_type", "pure") or "pure").strip().lower()
        mut_counts[mut] += 1
        tmpl = backend.select_morphism_template(morphism)
        if not tmpl or not tmpl.strip():
            failed_count += 1
            errors.append(f"{morphism.morphism_id}: Empty code template")
            continue
        ok, err = backend.validate_syntax(tmpl, allow_placeholders=True)
        if ok:
            valid_count += 1
        else:
            failed_count += 1
            errors.append(f"{morphism.morphism_id}: Syntax Error: {err}")

    total = len(morphisms)
    print("\n==================================================")
    print(f" VALIDATION RESULTS FOR: {target_path.name}")
    print("==================================================")
    print(f" Source                   : {label}")
    print(f" Total Morphisms Checked  : {total}")
    print(f" Mutation Breakdown       : {dict(sorted(mut_counts.items()))}")
    print(f" Syntactically Valid      : {valid_count}")
    print(f" Failed Morphisms         : {failed_count}")
    print(f" Success Rate             : {(valid_count / total * 100):.2f}%" if total else "0.00%")

    if errors:
        print("\n[!] Top Errors:")
        for err in errors[:10]:
            print(f"  - {err}")
        sys.exit(1)
    print("\n[+] Validation passed 100% cleanly.")


def cmd_audit(args: argparse.Namespace) -> None:
    """Audit compiled SQLite universe topology, carrier lattice, and coherent coercions."""
    db_path = Path(getattr(args, "db", None) or "modules/universe.db")
    modules_dir = str(getattr(args, "modules_dir", "modules") or "modules")
    ensure_universe_compiled(modules_dir=modules_dir, db_path=str(db_path))

    try:
        compiled = load_compiled_universe(db_path)
    except Exception as exc:
        print(f"[X] Audit Load Error: {exc}")
        sys.exit(1)

    lattice = CarrierLattice(
        type_parents=compiled.type_parents,
        state_parents=compiled.state_parents,
        top_types=compiled.top_types,
        type_variances=compiled.type_variances,
        variadic_variances=compiled.variadic_variances,
        formats=compiled.formats,
        property_schema=getattr(compiled, "property_schema", None),
        effect_grades=getattr(compiled, "effect_grades", None),
    )
    coercion_graph = CoercionSubcategory.build(compiled.morphisms, lattice)

    total_morphisms = len(compiled.morphisms)
    loaded_modules = sorted(
        {
            str(get_attr(m, "module_name", "") or "").strip().lower()
            for m in compiled.morphisms
            if str(get_attr(m, "module_name", "") or "").strip()
        }
    )
    loaded_set = set(loaded_modules)
    type_edge_count = sum(len(v) for v in compiled.type_parents.values())
    state_edge_count = sum(len(v) for v in compiled.state_parents.values())
    tier1_coercions = sum(1 for e in coercion_graph.edges if not e.lossy and not e.requires_intent)
    tier2_coercions = len(coercion_graph.edges) - tier1_coercions

    entry_morphisms = 0
    terminal_morphisms = 0
    for morphism in compiled.morphisms:
        dom_slots = list((get_attr(morphism, "domain", {}) or {}).values())
        cod_slots = list((get_attr(morphism, "codomain", {}) or {}).values())
        has_req_data = any(
            bool(get_attr(s, "required", True)) and derive_value_class(s) == "data"
            for s in dom_slots
        )
        if not has_req_data:
            entry_morphisms += 1

        mut = str(get_attr(morphism, "mutation_type", "pure") or "pure").strip().lower()
        has_release = any(
            str(get_attr(s, "resource_mode", "value") or "value").strip().lower() == "release"
            for s in dom_slots
        )
        has_non_void_cod = any(
            str(get_attr(s, "carrier", "void") or "void").strip().lower() not in ("", "void", "none")
            for s in cod_slots
        )
        if mut == "sink" or has_release or not has_non_void_cod:
            terminal_morphisms += 1

    missing_imports = {
        mod: missing
        for mod, imps in sorted(compiled.module_imports.items())
        for missing in ([imp for imp in imps if imp.lower() not in loaded_set],)
        if missing
    }

    summary = {
        "schema_version": str(compiled.schema_version),
        "total_morphisms": total_morphisms,
        "modules_loaded": loaded_modules,
        "module_count": len(loaded_modules),
        "carrier_lattice_edges": type_edge_count,
        "typestate_edges": state_edge_count,
        "coercions_total": len(coercion_graph.edges),
        "coercions_tier1": tier1_coercions,
        "coercions_tier2": tier2_coercions,
        "entry_morphisms": entry_morphisms,
        "terminal_release_morphisms": terminal_morphisms,
        "missing_module_imports": missing_imports,
    }

    table = Table(
        title=f"STRATA SQLite v{compiled.schema_version} Universe Audit ({total_morphisms} Morphisms)",
        box=box.ROUNDED,
        border_style="cyan",
    )
    table.add_column("Metric", style="bold yellow")
    table.add_column("Value", style="bold white")
    table.add_column("Status", style="bold green")

    table.add_row("Total Morphisms", str(total_morphisms), "[green]PASS[/green]" if total_morphisms > 0 else "[red]EMPTY[/red]")
    table.add_row("Modules Loaded", f"{len(loaded_modules)} ({', '.join(loaded_modules)})", "[green]OK[/green]")
    table.add_row("Carrier Lattice Edges", str(type_edge_count), "[green]OK[/green]")
    table.add_row("Typestate Edges", str(state_edge_count), "[green]OK[/green]")
    table.add_row(
        "Coercion Morphisms",
        f"{len(coercion_graph.edges)} (Tier-1={tier1_coercions}, Tier-2={tier2_coercions})",
        "[green]OK[/green]",
    )
    table.add_row("Entry Morphisms", str(entry_morphisms), "Zero required data inputs")
    table.add_row("Terminal / Release Morphisms", str(terminal_morphisms), "Sink / release / void codomain")
    table.add_row(
        "Missing Module Imports",
        str(missing_imports) if missing_imports else "0",
        "[green]PASS (0)[/green]" if not missing_imports else "[red]MISSING[/red]",
    )
    console.print(table)

    out_path_str = str(getattr(args, "output", "") or "").strip()
    if out_path_str:
        out_path = Path(out_path_str)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[+] Audit report saved to '{out_path}'.")

    if total_morphisms == 0 or missing_imports:
        print("[X] Universe audit failed due to empty universe or missing module imports.")
        sys.exit(1)


def _scan_models(subdir: str, preferred: Tuple[str, ...] = (), *, require_dir_only: bool = False) -> List[str]:
    base_dir = Path(MODELS_DIR) / subdir
    if not base_dir.is_dir():
        return []
    raw = sorted(
        p.name
        for p in base_dir.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (not require_dir_only or not p.name.endswith("-GGUF"))
    )
    prefs = [str(p).strip() for p in preferred if str(p).strip()]
    if not prefs:
        return raw
    ordered = [d for p in prefs for d in raw if d == p]
    ordered.extend(d for d in raw if d not in ordered)
    return ordered


def execute_unified_pipeline(
    prompt: str,
    *,
    compiled_universe: Any = None,
    orchestrator: Any = None,
    profile_code: str = "0",
    model_manager: Any = None,
    reranker: Any = None,
    sandbox: Any = None,
    execute_sandbox: bool = False,
    timeout: float = DEFAULT_SANDBOX_TIMEOUT,
    debug: bool = False,
    render: bool = True,
    console_obj: Optional[Console] = None,
    pipeline: Optional[Any] = None,
) -> Dict[str, Any]:
    """Single canonical synthesis entry point wrapping StrataPipeline."""
    out_c = console_obj or console
    spec = resolve_profile_spec(profile_code)
    t0 = time.perf_counter()

    source_universe = compiled_universe if compiled_universe is not None else orchestrator
    active_pipeline = pipeline
    if active_pipeline is None:
        active_pipeline = build_strata_pipeline_for_profile(
            source_universe,
            spec,
            model_manager=model_manager,
            reranker=reranker,
            sandbox=sandbox,
            timeout=timeout,
        )

    res = active_pipeline.run(prompt, execute=bool(execute_sandbox))
    latency_ms = (time.perf_counter() - t0) * 1000.0

    steps = list(res.derivation.steps) if res.derivation is not None else []
    path_ids = [s.morphism_id for s in steps]
    sb_res = dict(res.sandbox_result) if isinstance(res.sandbox_result, dict) else {}
    if not execute_sandbox:
        sb_status = "SKIPPED (--no-exec)"
    elif sb_res.get("success", False) or res.ok:
        sb_status = "PASSED"
    else:
        sb_status = f"FAILED ({res.refusal_kind or 'SANDBOX_ERROR'})"

    if render:
        if debug:
            if res.program is not None:
                prog_summary = (
                    f"source_mode={res.program.source_mode} | terms={len(res.program.flatten_terms())}"
                    + (f" | deliverable={res.program.deliverable}" if res.program.deliverable else "")
                )
                if res.warnings:
                    prog_summary += "\nwarnings: " + "; ".join(res.warnings)
                out_c.print(
                    Panel(
                        prog_summary,
                        title=f"[cyan]Layer 0 ProgramTerm ({spec.display_name})[/cyan]",
                        border_style="cyan",
                        padding=(0, 1),
                    )
                )
            if steps:
                out_c.print(
                    Panel(
                        "\n".join(_format_step_lines(steps)),
                        title=f"[yellow]Layer 2 Derivation ({res.coercion_count} coercion(s))[/yellow]",
                        border_style="yellow",
                        padding=(0, 1),
                    )
                )

        if res.ok and res.code:
            arrows = " -> ".join(path_ids)
            out_c.print(
                f"\n[bold yellow]Unified Path ({latency_ms:.2f}ms, coercions={res.coercion_count}):[/bold yellow] "
                f"[bold cyan]{arrows}[/bold cyan]"
            )
            backend = active_pipeline.language_backend or get_active_language_backend()
            syn_lang = (backend.name if backend is not None else "") or "python"
            out_c.print(
                Panel(
                    Syntax(res.code, syn_lang, theme="monokai", line_numbers=True),
                    title=f"[bold green]Synthesized Code ({spec.display_name})[/bold green]",
                    border_style="green",
                    padding=(0, 1),
                )
            )
            if debug or execute_sandbox:
                rt_note = f" | runtime_setups={len(res.runtime_setups)}" if res.runtime_setups else ""
                out_c.print(f"[dim]Sandbox: {sb_status}{rt_note}[/dim]\n")
        else:
            out_c.print(
                f"\n[bold red][!] Refused at stage '{res.stage_failed}' "
                f"({res.refusal_kind}):[/bold red] {res.error}\n"
            )
            if debug and res.code:
                out_c.print(Panel(res.code, title="[red]Emitted Code Before Failure[/red]", border_style="red", padding=(0, 1)))

    return {
        "ok": bool(res.ok),
        "engine": "unified",
        "prompt": prompt,
        "profile": spec.code,
        "path": path_ids,
        "coercions": int(res.coercion_count),
        "latency_ms": latency_ms,
        "code": res.code,
        "stage_failed": res.stage_failed,
        "refusal_kind": res.refusal_kind,
        "error": res.error,
        "warnings": list(res.warnings),
        "runtime_setups": list(res.runtime_setups),
        "sandbox_status": sb_status,
        "sandbox_result": sb_res,
        "certificate_tier": getattr(res, "certificate_tier", "REFUSED"),
        "certificate": getattr(res, "certificate", None),
    }


class StrataShell(cmd.Cmd):
    """Interactive studio shell for STRATA unified program synthesis."""

    prompt = "\033[1;36mSTRATA [Profile 0: Pure Symbolic]\033[0m > "

    def emptyline(self) -> None:
        pass

    def __init__(
        self,
        db_path: str = "modules/universe.db",
        initial_profile: str = "0",
        embedder: str = "",
        llm: str = "",
        device: str = "auto",
        debug: bool = False,
        interactive: bool = True,
        no_exec: bool = False,
        exec_sandbox: bool = False,
        timeout: float = DEFAULT_SANDBOX_TIMEOUT,
        reranker: Optional[bool] = None,
        reranker_model: Optional[str] = None,
        allowed_capabilities: Optional[Union[str, List[str], Set[str]]] = None,
    ) -> None:
        super().__init__()
        self.db_path = db_path
        self.device = device
        self.embedder_request = embedder
        self.llm_request = llm
        try:
            self.embedder_name = select_optimal_embedder(embedder)
        except Exception:
            self.embedder_name = embedder
        try:
            self.llm_name = select_optimal_llm(llm)
        except Exception:
            self.llm_name = llm
        self.active_profile = "0"
        self.debug = bool(debug)
        self.interactive = bool(interactive)
        self.timeout = float(timeout)
        self.history: List[Dict[str, Any]] = []
        self._pipeline_cache: Optional[Tuple[Tuple[Any, ...], Any]] = None

        if exec_sandbox:
            self.no_exec = False
        elif no_exec:
            self.no_exec = True
        else:
            self.no_exec = not settings.sandbox_enabled

        self._reranker_override: Optional[bool] = reranker
        if reranker is not None:
            settings.use_reranker = bool(reranker)
            os.environ["STRATA_USE_RERANKER"] = "1" if reranker else "0"
        self.use_reranker = bool(settings.use_reranker)

        if reranker_model is not None:
            settings.reranker_model = reranker_model
            os.environ["STRATA_RERANKER_MODEL"] = str(reranker_model)
        self.reranker_model = settings.reranker_model

        if isinstance(allowed_capabilities, str):
            self.allowed_capabilities: Set[str] = {c.strip() for c in allowed_capabilities.split(",") if c.strip()}
        else:
            self.allowed_capabilities = set(allowed_capabilities or ())
        if self.allowed_capabilities:
            os.environ["STRATA_ALLOWED_CAPABILITIES"] = ",".join(sorted(self.allowed_capabilities))

        env_mods = os.environ.get("STRATA_MODULES_DIR")
        db_parent = Path(db_path).parent
        modules_dir = env_mods or (
            db_parent if db_path and str(db_parent) not in ("", ".", "modules") else (settings.modules_dir or db_parent)
        )
        self.modules_dir = str(modules_dir)

        if self.interactive:
            console.print("\n[bold cyan][*] Initializing STRATA Engine...[/bold cyan]")
        t0 = time.perf_counter()
        ensure_universe_compiled(modules_dir=self.modules_dir, db_path=db_path)
        self.compiled_universe: CompiledUniverse = load_compiled_universe(db_path)
        fixtures_dir = Path(__file__).resolve().parent.parent / "benchmarks" / "fixtures" / "media"
        asset_dirs = [fixtures_dir] if fixtures_dir.is_dir() else []
        self.sandbox = GEVRSandbox(
            allowed_capabilities=self.allowed_capabilities,
            asset_dirs=asset_dirs,
        )
        load_ms = (time.perf_counter() - t0) * 1000.0
        if self.interactive:
            console.print(f"[bold green][+] Loaded {len(self.compiled_universe.morphisms):,} morphisms ({load_ms:.1f}ms)[/bold green]\n")

        self._switch_profile(initial_profile, embedder=embedder, llm=llm, verbose=False)
        if self.interactive:
            self._render_dashboard()

    def _switch_profile(self, target: str, *, embedder: str = "", llm: str = "", verbose: bool = True) -> None:
        spec = resolve_profile_spec(target)
        mm = ModelManager.get_instance()
        emb_arg = embedder or self.embedder_request
        llm_arg = llm or self.llm_request

        if spec.pure_symbolic:
            mm.cleanup()
        else:
            mm.initialize_profile(spec.code, embedder_name=emb_arg, llm_name=llm_arg)
            if mm.embedder_name:
                self.embedder_name = mm.embedder_name
            if mm.llm_name:
                self.llm_name = mm.llm_name

        self.active_profile = spec.code
        os.environ["STRATA_PROFILE"] = spec.code
        settings.profile = spec.code
        self._pipeline_cache = None
        self.prompt = f"\033[1;36mSTRATA [{spec.display_name}]\033[0m > "
        if verbose:
            console.print(f"[bold green][+] Active Profile -> {spec.display_name}[/bold green]")

    def _render_dashboard(self) -> None:
        modules = sorted({m.module_name for m in self.compiled_universe.morphisms if m.module_name})
        spec = resolve_profile_spec(self.active_profile)
        dev = HardwareProfiler.get_optimal_device()
        shortcuts = " | ".join(f"{k}=Profile {v}" for k, v in QUICK_PROFILE_SHORTCUTS)

        grid = Table(box=box.ROUNDED, show_header=False, border_style="cyan", expand=True)
        grid.add_column("Property", style="bold yellow", width=22)
        grid.add_column("Value", style="white")
        grid.add_row("Active Profile", spec.display_name)
        grid.add_row("Hardware", dev.upper())
        grid.add_row("Compiled Universe", f"{len(self.compiled_universe.morphisms):,} morphisms across {len(modules)} modules")
        grid.add_row("Sandbox Execution", "DISABLED (--no-exec)" if self.no_exec else "ENABLED")
        grid.add_row("Reranker", "ON" if self.use_reranker else "OFF")
        grid.add_row("Shortcuts", f"{shortcuts} | debug | exec | status | modules | exit")
        console.print(Panel(grid, title="[bold cyan]STRATA Unified Synthesis Studio[/bold cyan]", border_style="cyan"))

    def do_profile(self, arg: str) -> None:
        val = (arg or "").strip()
        if not val:
            console.print(f"[*] Active Profile: {resolve_profile_spec(self.active_profile).display_name}")
            return
        try:
            self._switch_profile(val)
        except Exception as exc:
            console.print(f"[bold red][!] Profile switch failed:[/bold red] {exc}")

    def do_debug(self, arg: str) -> None:
        self.debug = _parse_bool_flag(arg, self.debug)
        console.print(f"[bold yellow][*] Debug mode -> {'ON' if self.debug else 'OFF'}[/bold yellow]")

    def do_exec(self, arg: str) -> None:
        enabled = _parse_bool_flag(arg, not self.no_exec)
        self.no_exec = not enabled
        console.print(f"[bold yellow][*] Sandbox execution -> {'ENABLED' if enabled else 'DISABLED'}[/bold yellow]")

    def do_reranker(self, arg: str) -> None:
        self.use_reranker = _parse_bool_flag(arg, self.use_reranker)
        self._reranker_override = self.use_reranker
        settings.use_reranker = self.use_reranker
        self._pipeline_cache = None
        if (
            not self.use_reranker
            and resolve_profile_spec(self.active_profile).uses_choice_scorer
            and not getattr(ModelManager.get_instance(), "_llm_logits_all", False)
        ):
            self._switch_profile(self.active_profile, verbose=False)
        console.print(f"[bold yellow][*] Neural reranker -> {'ON' if self.use_reranker else 'OFF'}[/bold yellow]")

    def do_status(self, _arg: str) -> None:
        self._render_dashboard()

    def do_models(self, _arg: str) -> None:
        embs = _scan_models("embeddings", settings.preferred_embedders, require_dir_only=True)
        llms = _scan_models("llms", settings.preferred_llms)
        rrs = get_available_rerankers()
        decs = get_available_decision_models()
        console.print(f"Embedders       : {embs}")
        console.print(f"LLMs            : {llms}")
        console.print(f"Rerankers       : {rrs}")
        console.print(f"Decision Models : {decs} (opt-in via --reranker-model)")

    def do_modules(self, _arg: str) -> None:
        counts = Counter(m.module_name for m in self.compiled_universe.morphisms if m.module_name)
        for mod, cnt in sorted(counts.items()):
            console.print(f"  {mod:16s} {cnt:4d} morphisms")

    def do_history(self, _arg: str) -> None:
        for i, item in enumerate(self.history, start=1):
            console.print(f"{i}. [{item['profile']}] ok={item['ok']} :: {item['prompt']}")

    def do_clear(self, _arg: str) -> None:
        os.system("cls" if os.name == "nt" else "clear")
        self._render_dashboard()

    def do_new(self, _arg: str) -> None:
        self.history.clear()
        self._pipeline_cache = None
        console.print("[green][+] Session cleared.[/green]")

    def do_exit(self, _arg: str) -> bool:
        ModelManager.get_instance().cleanup()
        return True

    def do_quit(self, arg: str) -> bool:
        return self.do_exit(arg)

    def default(self, line: str) -> Optional[bool]:
        prompt = (line or "").strip()
        if not prompt:
            return None

        if prompt.startswith("/"):
            parts = prompt[1:].split(maxsplit=1)
            cmd_name = parts[0].lower()
            cmd_arg = parts[1] if len(parts) > 1 else ""
            if cmd_name == "profile":
                self.do_profile(cmd_arg)
                return None
            if cmd_name in ("debug", "dbg"):
                self.do_debug(cmd_arg)
                return None
            if cmd_name == "exec":
                self.do_exec(cmd_arg)
                return None
            if cmd_name in ("reranker", "rerank"):
                self.do_reranker(cmd_arg)
                return None
            if cmd_name == "status":
                self.do_status(cmd_arg)
                return None
            if cmd_name in ("modules", "domains"):
                self.do_modules(cmd_arg)
                return None
            if cmd_name == "models":
                self.do_models(cmd_arg)
                return None
            if cmd_name in ("history", "hist"):
                self.do_history(cmd_arg)
                return None
            if cmd_name in ("clear", "cls"):
                self.do_clear(cmd_arg)
                return None
            if cmd_name in ("new", "reset"):
                self.do_new(cmd_arg)
                return None
            if cmd_name in ("exit", "quit", "q"):
                return self.do_exit(cmd_arg)

        shortcut_map = dict(QUICK_PROFILE_SHORTCUTS)
        if prompt in shortcut_map:
            self._switch_profile(shortcut_map[prompt])
            return None

        query_debug = self.debug
        if "--debug" in prompt:
            prompt = prompt.replace("--debug", "").strip()
            query_debug = True

        spec = resolve_profile_spec(self.active_profile)
        mm = ModelManager.get_instance()
        want_reranker = (
            bool(spec.uses_reranker and settings.use_reranker)
            if self._reranker_override is None
            else (spec.uses_reranker and self._reranker_override)
        )
        rr_obj = None
        if want_reranker:
            try:
                rr_obj = build_reranker(
                    model_name_or_path=self.reranker_model,
                    device=self.device,
                    cascade_model=settings.reranker_cascade_model,
                    cascade_band=settings.reranker_cascade_band,
                )
            except Exception:
                rr_obj = None

        cache_key = (
            spec.code,
            (mm.current_profile_name or "", mm.embedder_name or "", mm.llm_name or ""),
            want_reranker,
            self.reranker_model or "",
            settings.reranker_cascade_model or "",
            settings.reranker_cascade_band,
            settings.choice_scorer_mode,
            settings.retrieval_rrf_dense_weight_mode,
            settings.binder_grounding_mode,
            bool(settings.allow_model_estimated_scalars),
            settings.llm_schema_decode_mode,
            int(settings.elaboration_best_of_k),
            bool(settings.enable_dynamic_small_universe_calibration),
            int(settings.max_coercion_hops),
            self.timeout,
            len(self.compiled_universe.morphisms),
        )
        if self._pipeline_cache is not None and self._pipeline_cache[0] == cache_key:
            active_pipe = self._pipeline_cache[1]
        else:
            active_pipe = build_strata_pipeline_for_profile(
                self.compiled_universe,
                spec,
                model_manager=mm,
                reranker=rr_obj,
                sandbox=self.sandbox,
                timeout=self.timeout,
            )
            self._pipeline_cache = (cache_key, active_pipe)

        record = execute_unified_pipeline(
            prompt,
            compiled_universe=self.compiled_universe,
            profile_code=spec.code,
            model_manager=mm,
            reranker=rr_obj,
            sandbox=self.sandbox,
            execute_sandbox=(not self.no_exec),
            timeout=self.timeout,
            debug=query_debug,
            pipeline=active_pipe,
        )
        self.history.append(record)
        return None


def cmd_shell(args: argparse.Namespace) -> None:
    apply_strata_runtime_flags(args)
    shell = StrataShell(
        db_path=getattr(args, "db", "modules/universe.db"),
        initial_profile=getattr(args, "profile", "0"),
        embedder=getattr(args, "embedder", ""),
        llm=getattr(args, "llm", ""),
        device=getattr(args, "device", "auto"),
        debug=bool(getattr(args, "debug", False)),
        interactive=True,
        no_exec=bool(getattr(args, "no_exec", False)),
        exec_sandbox=bool(getattr(args, "exec_sandbox", False)),
        timeout=float(getattr(args, "timeout", DEFAULT_SANDBOX_TIMEOUT)),
        reranker=getattr(args, "reranker", None),
        reranker_model=getattr(args, "reranker_model", None),
        allowed_capabilities=getattr(args, "allow_capabilities", ""),
    )
    shell.cmdloop()


def cmd_run(args: argparse.Namespace) -> None:
    apply_strata_runtime_flags(args)
    prompt = str(getattr(args, "prompt", "") or "").strip()
    if not prompt:
        console.print("[bold red][!] Prompt must not be empty.[/bold red]")
        sys.exit(1)

    profile = getattr(args, "profile", "0")
    shell = StrataShell(
        db_path=getattr(args, "db", "modules/universe.db"),
        initial_profile=profile,
        embedder=getattr(args, "embedder", ""),
        llm=getattr(args, "llm", ""),
        device=getattr(args, "device", "auto"),
        debug=bool(getattr(args, "debug", False)),
        interactive=False,
        no_exec=bool(getattr(args, "no_exec", False)),
        exec_sandbox=bool(getattr(args, "exec_sandbox", False)),
        timeout=float(getattr(args, "timeout", DEFAULT_SANDBOX_TIMEOUT)),
        reranker=getattr(args, "reranker", None),
        reranker_model=getattr(args, "reranker_model", None),
        allowed_capabilities=getattr(args, "allow_capabilities", ""),
    )
    try:
        shell.default(f"{prompt} --debug" if getattr(args, "debug", False) else prompt)
    finally:
        ModelManager.get_instance().cleanup()

    if shell.history:
        last = shell.history[-1]
        cert_out = str(getattr(args, "cert_out", "") or "").strip()
        if cert_out and last.get("certificate") is not None:
            cert_path = Path(cert_out)
            cert_path.parent.mkdir(parents=True, exist_ok=True)
            cert_path.write_text(json.dumps(last["certificate"], indent=2), encoding="utf-8")
        if not last.get("code"):
            sys.exit(2)
        if getattr(args, "exec_sandbox", False) and not last.get("sandbox_result", {}).get("success", False):
            sys.exit(3)


def cmd_verify_cert(args: argparse.Namespace) -> None:
    """Independently verify a `strata_certificate_v1` JSON file with zero LLM/network calls."""
    try:
        from .certificates import verify_certificate
    except (ImportError, ValueError):
        from certificates import verify_certificate

    cert_path = Path(args.cert_file)
    if not cert_path.is_file():
        print(f"[!] Certificate file not found: {cert_path}")
        sys.exit(1)
    try:
        cert = json.loads(cert_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[!] Failed to parse certificate JSON '{cert_path}': {exc}")
        sys.exit(1)

    ver = verify_certificate(
        cert,
        db_path=getattr(args, "db", "modules/universe.db"),
        verify_universe=(not bool(getattr(args, "skip_universe_digest", False))),
        require_certified=bool(getattr(args, "require_certified", False)),
    )
    payload = {
        "ok": ver.ok,
        "strict_certified": ver.strict_certified,
        "certificate_tier": ver.certificate_tier,
        "checks": ver.checks,
        "errors": list(ver.errors),
        "warnings": list(ver.warnings),
        "universe_digest": ver.universe_digest,
        "code_sha256": ver.code_sha256,
    }
    if bool(getattr(args, "json_output", False)):
        print(json.dumps(payload, indent=2))
    else:
        badge = "PASS" if ver.ok else "FAIL"
        print(
            f"[verify-cert] {badge} | tier={ver.certificate_tier} "
            f"| strict_certified={ver.strict_certified} "
            f"| errors={list(ver.errors)}"
        )
    if not ver.ok:
        sys.exit(1)


def cmd_introspect(args: argparse.Namespace) -> None:
    """Introspect Python module/class symbols into canonical five-axis STRATA morphisms."""
    try:
        from .drivers.python.introspector import introspect_python_target, merge_introspected_morphisms
    except (ImportError, ValueError):
        from drivers.python.introspector import introspect_python_target, merge_introspected_morphisms

    symbols = [s.strip() for s in str(getattr(args, "symbols", "") or "").split(",") if s.strip()]
    if not symbols:
        print("[!] --symbols requires a comma-separated list of Python attribute/method names.")
        sys.exit(1)

    cls_target = None
    recv_carrier = None
    raw_ct = str(getattr(args, "class_target", "") or "").strip()
    if raw_ct:
        if ":" in raw_ct:
            cls_target, recv_carrier = [p.strip() for p in raw_ct.split(":", 1)]
        else:
            cls_target = raw_ct

    merge_path = Path(args.merge) if getattr(args, "merge", None) else None
    existing = None
    if merge_path is not None and merge_path.is_file():
        existing = json.loads(merge_path.read_text(encoding="utf-8"))

    generated = introspect_python_target(
        args.module,
        symbols,
        import_target=getattr(args, "import_target", None) or None,
        import_alias=getattr(args, "alias", None) or None,
        class_target=cls_target,
        receiver_carrier=recv_carrier,
        receiver_slot=getattr(args, "receiver_slot", None) or None,
        codomain_carrier=getattr(args, "codomain_carrier", None) or None,
        id_prefix=getattr(args, "id_prefix", None) or None,
        mutation_type=getattr(args, "mutation_type", "pure") or "pure",
        max_optional_params=int(getattr(args, "max_optional_params", 2)),
        existing_manifest=existing,
    )
    if merge_path is not None:
        added_cnt, added_ids = merge_introspected_morphisms(
            merge_path,
            generated,
            dry_run=bool(getattr(args, "dry_run", False)),
        )
        mode_tag = "DRY-RUN" if getattr(args, "dry_run", False) else "MERGED"
        print(f"[*] [{mode_tag}] Introspected {len(generated)} morphism(s); added {added_cnt} new to '{merge_path}': {added_ids}")
    else:
        print(json.dumps(generated, indent=2))


def _add_runtime_flags(parser: argparse.ArgumentParser, profile_help: str) -> None:
    parser.add_argument("--db", type=str, default="modules/universe.db", help="Path to SQLite universe database")
    parser.add_argument("--profile", type=str, default="0", help=profile_help)
    parser.add_argument("--debug", "-d", action="store_true", help="Enable verbose debug output across pipeline layers")
    parser.add_argument("--embedder", type=str, default="", help="Embedding model name (empty = auto-discover)")
    parser.add_argument("--llm", type=str, default="", help="LLM model name (empty = auto-discover)")
    parser.add_argument("--reranker", dest="reranker", action="store_true", default=None, help="Enable neural reranker")
    parser.add_argument("--no-reranker", dest="reranker", action="store_false", help="Disable neural reranker")
    parser.add_argument("--reranker-model", type=str, default=None, help="Neural reranker model name")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"], help="Compute device")
    parser.add_argument("--no-exec", action="store_true", help="Skip GEVR sandbox execution")
    parser.add_argument("--exec", dest="exec_sandbox", action="store_true", default=False, help="Enable GEVR sandbox execution")
    parser.add_argument("--allow-capabilities", type=str, default="", help="Comma-separated sandbox capabilities (e.g. net.http,fs.read)")
    parser.add_argument("--timeout", type=float, default=DEFAULT_SANDBOX_TIMEOUT, help="Sandbox timeout in seconds")
    register_strata_runtime_flags(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="STRATA Unified Toolchain CLI & Studio",
    )
    parser.add_argument("--debug", "-d", action="store_true", help="Enable verbose debug mode")
    subparsers = parser.add_subparsers(dest="command", required=False)

    p_compile = subparsers.add_parser("compile", help="Compile canonical module JSONs into SQLite Schema v8 universe DB")
    p_compile.add_argument("--modules-dir", type=str, default="modules", help="Directory containing module JSON files")
    p_compile.add_argument("--output", type=str, default="modules/universe.db", help="Target SQLite DB path")
    p_compile.add_argument("--modules", nargs="*", default=None, help="Optional module filter")
    p_compile.add_argument("--clean", action="store_true", help="Purge target database before compiling")
    p_compile.set_defaults(func=cmd_compile)

    p_validate = subparsers.add_parser("validate", help="Validate schema and syntax across SQLite Schema v8 DB or module JSON")
    p_validate.add_argument("target", nargs="?", default="modules/universe.db", help="Path to SQLite .db or module .json file")
    p_validate.add_argument("--db", type=str, default=None, help="Optional explicit SQLite DB path")
    p_validate.set_defaults(func=cmd_validate)

    p_audit = subparsers.add_parser("audit", help="Audit compiled SQLite Schema v8 universe topology, lattice, and coercions")
    p_audit.add_argument("--db", type=str, default="modules/universe.db", help="Path to SQLite universe database")
    p_audit.add_argument("--modules-dir", type=str, default="modules", help="Directory containing module JSON files")
    p_audit.add_argument("--output", type=str, default="", help="Optional JSON output report path")
    p_audit.set_defaults(func=cmd_audit)

    p_intro = subparsers.add_parser("introspect", help="Introspect Python APIs into canonical five-axis morphisms")
    p_intro.add_argument("--module", type=str, required=True, help="Target STRATA module name")
    p_intro.add_argument("--symbols", type=str, required=True, help="Comma-separated symbol/method names to introspect")
    p_intro.add_argument("--import-target", type=str, default="", help="Python dotted module to import (defaults to --module)")
    p_intro.add_argument("--alias", type=str, default="", help="Optional import alias for module-level calls")
    p_intro.add_argument("--class-target", type=str, default="", help="Optional ClassName[:Carrier] for method introspection")
    p_intro.add_argument("--receiver-slot", type=str, default="", help="Optional domain receiver placeholder name")
    p_intro.add_argument("--codomain-carrier", type=str, default="", help="Fallback codomain carrier when annotation absent")
    p_intro.add_argument("--id-prefix", type=str, default="", help="Optional morphism_id prefix")
    p_intro.add_argument("--mutation-type", type=str, default="pure", choices=["pure", "in_place", "sink"])
    p_intro.add_argument("--max-optional-params", type=int, default=2, help="Maximum optional kwargs to include per morphism")
    p_intro.add_argument("--merge", type=str, default="", help="Optional target manifest JSON path to merge into")
    p_intro.add_argument("--dry-run", action="store_true", help="Preview merge without modifying the target file")
    p_intro.set_defaults(func=cmd_introspect)

    p_run = subparsers.add_parser("run", help="Synthesize code for one prompt from CLI")
    p_run.add_argument("prompt", type=str, help="Formal or natural-language specification")
    p_run.add_argument("--cert-out", type=str, default="", help="Optional path to write replayable strata_certificate_v1 JSON")
    _add_runtime_flags(p_run, "Inference profile (0, A, B, C, D, E, O)")
    p_run.set_defaults(func=cmd_run)

    p_verify = subparsers.add_parser("verify-cert", help="Verify a strata_certificate_v1 JSON file with zero LLM calls")
    p_verify.add_argument("cert_file", type=str, help="Path to strata_certificate_v1 JSON file")
    p_verify.add_argument("--db", type=str, default="modules/universe.db", help="Compiled universe SQLite DB path")
    p_verify.add_argument("--require-certified", action="store_true", default=False, help="Require strict CERTIFIED_SMC or BOUNDARY_VERIFIED replay pass")
    p_verify.add_argument("--skip-universe-digest", action="store_true", default=False, help="Skip strict universe SHA-256 equality check")
    p_verify.add_argument("--json", dest="json_output", action="store_true", default=False, help="Emit structured JSON verification output")
    p_verify.set_defaults(func=cmd_verify_cert)

    p_shell = subparsers.add_parser("shell", help="Launch interactive STRATA synthesis studio")
    _add_runtime_flags(p_shell, "Initial inference profile (0, A, B, C, D, E, O)")
    p_shell.set_defaults(func=cmd_shell)

    return parser


def main() -> None:
    if len(sys.argv) == 1:
        StrataShell().cmdloop()
        return

    if len(sys.argv) == 2 and sys.argv[1] in ("--debug", "-d"):
        StrataShell(debug=True).cmdloop()
        return

    known_cmds = {"compile", "validate", "audit", "introspect", "run", "shell", "verify-cert", "-h", "--help"}
    if len(sys.argv) > 1 and sys.argv[1] not in known_cmds:
        if sys.argv[1] in ("--debug", "-d") and len(sys.argv) > 2 and sys.argv[2] not in known_cmds:
            sys.argv = [sys.argv[0], "run", sys.argv[2], "--debug"] + sys.argv[3:]
        elif sys.argv[1] not in ("-h", "--help"):
            sys.argv.insert(1, "run")

    args = build_parser().parse_args()
    if hasattr(args, "func"):
        args.func(args)
    else:
        cmd_shell(argparse.Namespace(db="modules/universe.db", profile="0", debug=getattr(args, "debug", False)))


if __name__ == "__main__":
    main()
