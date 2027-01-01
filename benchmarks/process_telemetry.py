"""
benchmarks/process_telemetry.py - Process-isolated CPU, RAM, VRAM, GPU utilization,
and per-layer latency telemetry for STRATA benchmark runners.

Strictly scopes hardware measurements to `os.getpid()` and its recursive child
processes (via `/proc`, `resource.getrusage`, `psutil` process trees, `torch.cuda`,
and native `libnvidia-ml.so.1` per-PID NVML queries) so background desktop or
other GPU/RAM workloads never contaminate STRATA measurements.
"""
from __future__ import annotations

import ctypes
import math
import os
import re
import resource
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import psutil as _psutil
except Exception:
    _psutil = None


class _NvmlProcessInfoV2(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("usedGpuMemory", ctypes.c_ulonglong),
        ("gpuInstanceId", ctypes.c_uint),
        ("computeInstanceId", ctypes.c_uint),
    ]


class _NvmlProcessUtilSample(ctypes.Structure):
    _fields_ = [
        ("pid", ctypes.c_uint),
        ("timeStamp", ctypes.c_ulonglong),
        ("smUtil", ctypes.c_uint),
        ("memUtil", ctypes.c_uint),
        ("encUtil", ctypes.c_uint),
        ("decUtil", ctypes.c_uint),
    ]


class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlProcessReader:
    """Thread-safe native ctypes wrapper around libnvidia-ml.so.1 for per-PID queries."""

    _instance: Optional["_NvmlProcessReader"] = None
    _inst_lock = threading.Lock()

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lib: Any = None
        self._handle: Any = None
        self._available = False
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() != 0:
                return
            handle = ctypes.c_void_p()
            dev_idx = 0
            raw_vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            if raw_vis:
                first_tok = raw_vis.split(",", 1)[0].strip()
                if first_tok.isdigit():
                    dev_idx = int(first_tok)
            if lib.nvmlDeviceGetHandleByIndex_v2(ctypes.c_uint(dev_idx), ctypes.byref(handle)) != 0:
                lib.nvmlShutdown()
                return
            self._lib = lib
            self._handle = handle
            self._available = True
        except Exception:
            self._lib = None
            self._handle = None
            self._available = False

    @classmethod
    def get_instance(cls) -> "_NvmlProcessReader":
        with cls._inst_lock:
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    @property
    def available(self) -> bool:
        return self._available and self._lib is not None and self._handle is not None

    def read_total_vram_used_mb(self) -> Optional[int]:
        if not self.available:
            return None
        with self._lock:
            try:
                mem = _NvmlMemory()
                rc = self._lib.nvmlDeviceGetMemoryInfo(self._handle, ctypes.byref(mem))
                if rc == 0:
                    return int(round(mem.used / (1024.0 * 1024.0)))
            except Exception:
                pass
        return None

    def read_pids_vram_mb(self, pids: Set[int]) -> Optional[float]:
        if not self.available or not pids:
            return None
        with self._lock:
            for fn_name in ("nvmlDeviceGetComputeRunningProcesses_v3", "nvmlDeviceGetComputeRunningProcesses_v2"):
                fn = getattr(self._lib, fn_name, None)
                if fn is None:
                    continue
                try:
                    cap = 64
                    cnt = ctypes.c_uint(cap)
                    infos = (_NvmlProcessInfoV2 * cap)()
                    rc = fn(self._handle, ctypes.byref(cnt), infos)
                    if rc == 7 and cnt.value > cap:
                        cap = int(cnt.value) + 8
                        infos = (_NvmlProcessInfoV2 * cap)()
                        rc = fn(self._handle, ctypes.byref(cnt), infos)
                    if rc != 0:
                        continue
                    total_bytes = 0
                    for i in range(cnt.value):
                        if int(infos[i].pid) in pids:
                            val = int(infos[i].usedGpuMemory)
                            if val > 0 and val < (1 << 60):
                                total_bytes += val
                    return round(total_bytes / (1024.0 * 1024.0), 2)
                except Exception:
                    continue
        return None

    def current_util_watermark(self) -> int:
        if not self.available:
            return 0
        fn = getattr(self._lib, "nvmlDeviceGetProcessUtilization", None)
        if fn is None:
            return 0
        with self._lock:
            try:
                cap = 128
                cnt = ctypes.c_uint(cap)
                samples = (_NvmlProcessUtilSample * cap)()
                rc = fn(self._handle, samples, ctypes.byref(cnt), ctypes.c_ulonglong(0))
                if rc != 0 or cnt.value == 0:
                    return 0
                return max(int(samples[i].timeStamp) for i in range(cnt.value))
            except Exception:
                return 0

    def read_pids_gpu_util(self, pids: Set[int], last_ts: int) -> Tuple[List[Tuple[int, int]], int]:
        if not self.available or not pids:
            return [], last_ts
        fn = getattr(self._lib, "nvmlDeviceGetProcessUtilization", None)
        if fn is None:
            return [], last_ts
        with self._lock:
            try:
                cap = 128
                cnt = ctypes.c_uint(cap)
                samples = (_NvmlProcessUtilSample * cap)()
                rc = fn(self._handle, samples, ctypes.byref(cnt), ctypes.c_ulonglong(max(0, int(last_ts))))
                if rc == 7 and cnt.value > cap:
                    cap = min(1024, int(cnt.value) + 16)
                    cnt = ctypes.c_uint(cap)
                    samples = (_NvmlProcessUtilSample * cap)()
                    rc = fn(self._handle, samples, ctypes.byref(cnt), ctypes.c_ulonglong(max(0, int(last_ts))))
                if rc != 0 or cnt.value == 0:
                    return [], last_ts
                out: List[Tuple[int, int]] = []
                max_ts = last_ts
                for i in range(cnt.value):
                    ts = int(samples[i].timeStamp)
                    if ts > max_ts:
                        max_ts = ts
                    if int(samples[i].pid) in pids and ts > last_ts:
                        sm_u = max(0, min(100, int(samples[i].smUtil)))
                        mem_u = max(0, min(100, int(samples[i].memUtil)))
                        out.append((sm_u, mem_u))
                return out, max_ts
            except Exception:
                return [], last_ts


_SELF_PROC = _psutil.Process(os.getpid()) if _psutil is not None else None


def get_process_tree_pids() -> Set[int]:
    """Return `{self_pid}` union all active descendant child PIDs spawned by this process."""
    self_pid = os.getpid()
    pids: Set[int] = {self_pid}
    if _SELF_PROC is not None:
        try:
            for ch in _SELF_PROC.children(recursive=True):
                pids.add(int(ch.pid))
        except Exception:
            pass
    return pids


def _read_self_status_kb() -> Tuple[Optional[float], Optional[float]]:
    rss_kb = None
    hwm_kb = None
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
    except Exception:
        pass
    return rss_kb, hwm_kb


def read_process_tree_ram_mb(pids: Optional[Set[int]] = None) -> Dict[str, Optional[float]]:
    """Measure RAM strictly belonging to `os.getpid()` and its live descendant children."""
    rss_kb, hwm_kb = _read_self_status_kb()
    hwm_mb = round(hwm_kb / 1024.0, 2) if hwm_kb is not None else None

    if _psutil is not None and _SELF_PROC is not None:
        target_pids = pids if pids is not None else get_process_tree_pids()
        total_rss = 0
        total_uss = 0
        got_uss = True
        self_pid = os.getpid()
        for pid in target_pids:
            try:
                proc = _SELF_PROC if pid == self_pid else _psutil.Process(pid)
                total_rss += int(proc.memory_info().rss)
                try:
                    total_uss += int(proc.memory_full_info().uss)
                except Exception:
                    got_uss = False
            except Exception:
                continue
        if total_rss > 0:
            return {
                "proc_rss_mb": round(total_rss / (1024.0 * 1024.0), 2),
                "proc_uss_mb": round(total_uss / (1024.0 * 1024.0), 2) if (got_uss and total_uss > 0) else None,
                "proc_hwm_mb": hwm_mb,
            }

    return {
        "proc_rss_mb": round(rss_kb / 1024.0, 2) if rss_kb is not None else None,
        "proc_uss_mb": None,
        "proc_hwm_mb": hwm_mb,
    }


def read_process_cpu_times() -> Dict[str, float]:
    """Read cumulative user/sys CPU seconds for this process and all waited children."""
    s = resource.getrusage(resource.RUSAGE_SELF)
    c = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "self_user": round(s.ru_utime, 4),
        "self_sys": round(s.ru_stime, 4),
        "child_user": round(c.ru_utime, 4),
        "child_sys": round(c.ru_stime, 4),
    }


def read_torch_cuda_mb() -> Dict[str, Optional[float]]:
    """Read PyTorch CUDA tensor memory strictly within this process (when CUDA is initialized)."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return {
            "alloc_mb": None,
            "peak_alloc_mb": None,
            "reserved_mb": None,
            "peak_reserved_mb": None,
        }
    try:
        if not torch_mod.cuda.is_available() or not torch_mod.cuda.is_initialized():
            return {
                "alloc_mb": None,
                "peak_alloc_mb": None,
                "reserved_mb": None,
                "peak_reserved_mb": None,
            }
        scale = 1024.0 * 1024.0
        return {
            "alloc_mb": round(float(torch_mod.cuda.memory_allocated()) / scale, 2),
            "peak_alloc_mb": round(float(torch_mod.cuda.max_memory_allocated()) / scale, 2),
            "reserved_mb": round(float(torch_mod.cuda.memory_reserved()) / scale, 2),
            "peak_reserved_mb": round(float(torch_mod.cuda.max_memory_reserved()) / scale, 2),
        }
    except Exception:
        return {
            "alloc_mb": None,
            "peak_alloc_mb": None,
            "reserved_mb": None,
            "peak_reserved_mb": None,
        }


def reset_torch_cuda_peaks() -> None:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return
    try:
        if torch_mod.cuda.is_available() and torch_mod.cuda.is_initialized():
            torch_mod.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def read_process_vram_mb(pids: Optional[Set[int]] = None) -> Optional[float]:
    """Read NVML per-PID GPU VRAM (MB) strictly for this process tree."""
    target_pids = pids if pids is not None else get_process_tree_pids()
    return _NvmlProcessReader.get_instance().read_pids_vram_mb(target_pids)


def read_total_gpu_vram_mb() -> Optional[int]:
    """Read device-wide GPU used VRAM (MB) via NVML without spawning nvidia-smi."""
    return _NvmlProcessReader.get_instance().read_total_vram_used_mb()


class ProcessResourceMonitor:
    """
    Context manager sampling strictly process-tree CPU, RAM, NVML VRAM, and NVML SM/mem
    utilization over an execution span (either a task or model initialization).
    """

    def __init__(self, sample_interval_s: float = 0.05) -> None:
        self.sample_interval_s = max(0.01, float(sample_interval_s))
        self.summary: Dict[str, Any] = {}
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._nvml = _NvmlProcessReader.get_instance()
        self._t0 = 0.0
        self._cpu0: Dict[str, float] = {}
        self._ram0: Dict[str, Optional[float]] = {}
        self._vram0: Optional[float] = None
        self._last_util_ts = 0
        self._rss_samples: List[float] = []
        self._vram_samples: List[float] = []
        self._sm_samples: List[int] = []
        self._mem_util_samples: List[int] = []
        self._data_lock = threading.Lock()

    def _take_sample(self) -> None:
        pids = get_process_tree_pids()
        ram = read_process_tree_ram_mb(pids)
        vram = self._nvml.read_pids_vram_mb(pids)
        util_pts: List[Tuple[int, int]] = []
        new_ts = self._last_util_ts
        if self._nvml.available:
            util_pts, new_ts = self._nvml.read_pids_gpu_util(pids, self._last_util_ts)

        with self._data_lock:
            if ram.get("proc_rss_mb") is not None:
                self._rss_samples.append(float(ram["proc_rss_mb"]))
            if vram is not None:
                self._vram_samples.append(float(vram))
            if util_pts:
                for sm_u, mem_u in util_pts:
                    self._sm_samples.append(int(sm_u))
                    self._mem_util_samples.append(int(mem_u))
            if new_ts > self._last_util_ts:
                self._last_util_ts = new_ts

    def _poll_loop(self) -> None:
        while not self._stop_event.wait(self.sample_interval_s):
            self._take_sample()

    def __enter__(self) -> "ProcessResourceMonitor":
        reset_torch_cuda_peaks()
        pids = get_process_tree_pids()
        self._t0 = time.perf_counter()
        self._cpu0 = read_process_cpu_times()
        self._ram0 = read_process_tree_ram_mb(pids)
        self._vram0 = self._nvml.read_pids_vram_mb(pids)
        self._last_util_ts = self._nvml.current_util_watermark()
        self._rss_samples = [float(self._ram0["proc_rss_mb"])] if self._ram0.get("proc_rss_mb") is not None else []
        self._vram_samples = [float(self._vram0)] if self._vram0 is not None else []
        self._sm_samples = []
        self._mem_util_samples = []
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll_loop, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._take_sample()

        wall_ms = round((time.perf_counter() - self._t0) * 1000.0, 2)
        cpu1 = read_process_cpu_times()
        pids = get_process_tree_pids()
        ram1 = read_process_tree_ram_mb(pids)
        vram1 = self._nvml.read_pids_vram_mb(pids)
        torch_cuda = read_torch_cuda_mb()

        d_su = max(0.0, round(cpu1["self_user"] - self._cpu0.get("self_user", 0.0), 4))
        d_ss = max(0.0, round(cpu1["self_sys"] - self._cpu0.get("self_sys", 0.0), 4))
        d_cu = max(0.0, round(cpu1["child_user"] - self._cpu0.get("child_user", 0.0), 4))
        d_cs = max(0.0, round(cpu1["child_sys"] - self._cpu0.get("child_sys", 0.0), 4))
        tot_cpu = round(d_su + d_ss + d_cu + d_cs, 4)
        wall_s = max(1e-6, wall_ms / 1000.0)
        cpu_util_pct = round((tot_cpu / wall_s) * 100.0, 2)

        with self._data_lock:
            rss_samps = list(self._rss_samples)
            vram_samps = list(self._vram_samples)
            sm_samps = list(self._sm_samples)
            mem_u_samps = list(self._mem_util_samples)

        start_rss = self._ram0.get("proc_rss_mb")
        end_rss = ram1.get("proc_rss_mb")
        peak_rss = round(max(rss_samps), 2) if rss_samps else end_rss
        mean_rss = round(sum(rss_samps) / len(rss_samps), 2) if rss_samps else end_rss
        delta_rss = round(float(end_rss) - float(start_rss), 2) if (start_rss is not None and end_rss is not None) else None

        peak_vram = round(max(vram_samps), 2) if vram_samps else vram1
        mean_vram = round(sum(vram_samps) / len(vram_samps), 2) if vram_samps else vram1

        sm_mean = round(sum(sm_samps) / len(sm_samps), 2) if sm_samps else None
        sm_peak = int(max(sm_samps)) if sm_samps else None
        mem_u_mean = round(sum(mem_u_samps) / len(mem_u_samps), 2) if mem_u_samps else None
        mem_u_peak = int(max(mem_u_samps)) if mem_u_samps else None

        self.summary = {
            "wall_ms": wall_ms,
            "cpu": {
                "self_user_s": d_su,
                "self_sys_s": d_ss,
                "child_user_s": d_cu,
                "child_sys_s": d_cs,
                "total_cpu_s": tot_cpu,
                "proc_cpu_util_pct": cpu_util_pct,
            },
            "ram_mb": {
                "start_rss_mb": start_rss,
                "end_rss_mb": end_rss,
                "peak_rss_mb": peak_rss,
                "mean_rss_mb": mean_rss,
                "delta_rss_mb": delta_rss,
                "end_uss_mb": ram1.get("proc_uss_mb"),
                "hwm_mb": ram1.get("proc_hwm_mb"),
            },
            "vram_mb": {
                "start_proc_mb": self._vram0,
                "end_proc_mb": vram1,
                "peak_proc_mb": peak_vram,
                "mean_proc_mb": mean_vram,
                "torch_alloc_peak_mb": torch_cuda.get("peak_alloc_mb"),
                "torch_reserved_peak_mb": torch_cuda.get("peak_reserved_mb"),
            },
            "gpu_util_pct": {
                "proc_sm_mean_pct": sm_mean,
                "proc_sm_peak_pct": sm_peak,
                "proc_mem_mean_pct": mem_u_mean,
                "proc_mem_peak_pct": mem_u_peak,
                "nvml_samples": len(sm_samps),
            },
            "sample_count": max(len(rss_samps), len(vram_samps), 1),
        }


def _percentile(sorted_vals: Sequence[float], pct: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 2)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    frac = rank - lo
    val = float(sorted_vals[lo]) * (1.0 - frac) + float(sorted_vals[hi]) * frac
    return round(val, 2)


def _mean_or_none(vals: Iterable[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in vals if v is not None]
    return round(sum(nums) / len(nums), 2) if nums else None


def _max_or_none(vals: Iterable[Optional[float]]) -> Optional[float]:
    nums = [float(v) for v in vals if v is not None]
    return round(max(nums), 2) if nums else None


def compute_run_summary(
    records: Sequence[Dict[str, Any]],
    init_info: Optional[Dict[str, Any]],
    total_wall_s: float,
) -> Dict[str, Any]:
    """Compute standardized run-level metrics, layer breakdown, tokens, and process-only hardware peaks."""
    n = len(records)
    passed = sum(1 for r in records if r.get("passed"))
    acceptable = sum(1 for r in records if r.get("acceptable"))
    status_counts: Dict[str, int] = {}
    cert_tiers: Dict[str, int] = {}
    cert_tier_passed: Dict[str, int] = {}
    cert_tier_acceptable: Dict[str, int] = {}
    refusal_kinds: Dict[str, int] = {}

    wall_list: List[float] = []
    llm_wall_list: List[float] = []
    non_llm_wall_list: List[float] = []
    layer_buckets: Dict[str, List[float]] = {}

    tot_pt = 0
    tot_ct = 0
    tot_thoughts = 0
    tot_answer = 0
    tot_all = 0
    tok_per_s_vals: List[float] = []
    calls_list: List[int] = []

    peak_rss_vals: List[Optional[float]] = []
    mean_rss_vals: List[Optional[float]] = []
    hwm_vals: List[Optional[float]] = []
    peak_vram_vals: List[Optional[float]] = []
    mean_vram_vals: List[Optional[float]] = []
    torch_alloc_vals: List[Optional[float]] = []
    sm_peak_vals: List[Optional[float]] = []
    sm_mean_vals: List[Optional[float]] = []
    mem_u_peak_vals: List[Optional[float]] = []
    mem_u_mean_vals: List[Optional[float]] = []
    cpu_util_vals: List[Optional[float]] = []
    tot_cpu_s = 0.0

    for rec in records:
        st = str(rec.get("status") or "UNKNOWN")
        status_counts[st] = status_counts.get(st, 0) + 1
        ct_tier = str(rec.get("certificate_tier") or "NONE")
        cert_tiers[ct_tier] = cert_tiers.get(ct_tier, 0) + 1
        if rec.get("passed"):
            cert_tier_passed[ct_tier] = cert_tier_passed.get(ct_tier, 0) + 1
        if rec.get("acceptable"):
            cert_tier_acceptable[ct_tier] = cert_tier_acceptable.get(ct_tier, 0) + 1
        rk = rec.get("refusal_kind")
        if rk:
            rks = str(rk)
            refusal_kinds[rks] = refusal_kinds.get(rks, 0) + 1

        w = float(rec.get("wall_ms") or 0.0)
        lw = float(rec.get("llm_wall_ms") or 0.0)
        nlw = float(rec.get("non_llm_wall_ms") if rec.get("non_llm_wall_ms") is not None else max(0.0, w - lw))
        wall_list.append(w)
        llm_wall_list.append(lw)
        non_llm_wall_list.append(nlw)

        lt = rec.get("layer_timings_ms")
        if isinstance(lt, dict):
            for lk, lv in lt.items():
                if lv is not None:
                    layer_buckets.setdefault(str(lk), []).append(float(lv))

        pt = int(rec.get("prompt_tokens") or 0)
        ct = int(rec.get("completion_tokens") or 0)
        tht = int(rec.get("thoughts_tokens") if rec.get("thoughts_tokens") is not None else (rec.get("reasoning_tokens") or 0))
        ant = rec.get("answer_tokens")
        if ant is None:
            ant = max(0, ct - tht) if ct > 0 else 0
        else:
            ant = int(ant)
        tt = int(rec.get("total_tokens") or (pt + ct))
        tot_pt += pt
        tot_ct += ct
        tot_thoughts += tht
        tot_answer += ant
        tot_all += tt
        if lw > 0 and ct > 0:
            tps = rec.get("tokens_per_sec")
            tok_per_s_vals.append(float(tps) if tps is not None else (ct / (lw / 1000.0)))
        calls_list.append(int(rec.get("llm_calls") or 0))

        tel = rec.get("telemetry")
        if isinstance(tel, dict):
            ram = tel.get("ram_mb") or {}
            vram = tel.get("vram_mb") or {}
            gutil = tel.get("gpu_util_pct") or {}
            cpu = tel.get("cpu") or {}
            peak_rss_vals.append(ram.get("peak_rss_mb"))
            mean_rss_vals.append(ram.get("mean_rss_mb"))
            hwm_vals.append(ram.get("hwm_mb"))
            peak_vram_vals.append(vram.get("peak_proc_mb"))
            mean_vram_vals.append(vram.get("mean_proc_mb"))
            torch_alloc_vals.append(vram.get("torch_alloc_peak_mb"))
            sm_peak_vals.append(gutil.get("proc_sm_peak_pct"))
            sm_mean_vals.append(gutil.get("proc_sm_mean_pct"))
            mem_u_peak_vals.append(gutil.get("proc_mem_peak_pct"))
            mem_u_mean_vals.append(gutil.get("proc_mem_mean_pct"))
            cpu_util_vals.append(cpu.get("proc_cpu_util_pct"))
            tot_cpu_s += float(cpu.get("total_cpu_s") or 0.0)
        else:
            mem_rec = rec.get("mem_mb") or {}
            gpu_rec = rec.get("gpu_mb") or {}
            peak_rss_vals.append(mem_rec.get("rss_mb"))
            hwm_vals.append(mem_rec.get("hwm_mb"))
            peak_vram_vals.append(gpu_rec.get("proc_used_mb"))

    init_d = init_info or {}
    init_tel = init_d.get("init_telemetry") if isinstance(init_d, dict) else None
    if isinstance(init_tel, dict):
        i_ram = init_tel.get("ram_mb") or {}
        i_vram = init_tel.get("vram_mb") or {}
        i_gutil = init_tel.get("gpu_util_pct") or {}
        i_cpu = init_tel.get("cpu") or {}
        peak_rss_vals.append(i_ram.get("peak_rss_mb"))
        hwm_vals.append(i_ram.get("hwm_mb"))
        peak_vram_vals.append(i_vram.get("peak_proc_mb"))
        torch_alloc_vals.append(i_vram.get("torch_alloc_peak_mb"))
        sm_peak_vals.append(i_gutil.get("proc_sm_peak_pct"))
        mem_u_peak_vals.append(i_gutil.get("proc_mem_peak_pct"))
        tot_cpu_s += float(i_cpu.get("total_cpu_s") or 0.0)

    sorted_wall = sorted(wall_list)
    layer_mean: Dict[str, float] = {}
    layer_p50: Dict[str, float] = {}
    for lk, lvals in sorted(layer_buckets.items()):
        layer_mean[lk] = round(sum(lvals) / max(1, len(lvals)), 2)
        p50 = _percentile(sorted(lvals), 50.0)
        if p50 is not None:
            layer_p50[lk] = p50

    denom = max(1, n)
    tot_calls = sum(calls_list)
    cert_precision: Dict[str, Dict[str, Any]] = {}
    for tier_key, tier_tot in sorted(cert_tiers.items()):
        tp = int(cert_tier_passed.get(tier_key, 0))
        ta = int(cert_tier_acceptable.get(tier_key, 0))
        cert_precision[tier_key] = {
            "total": int(tier_tot),
            "passed": tp,
            "acceptable": ta,
            "pass_precision": round(tp / max(1, tier_tot), 4),
            "acceptable_precision": round(ta / max(1, tier_tot), 4),
        }

    # Dual-track Paper-Core vs. Upgraded Software attribution breakdown
    core_passed_cnt = 0
    core_plus_id_cnt = 0
    sec_blocked_cnt = 0
    rescued_by_id: List[str] = []
    rescued_by_bok: List[str] = []
    rescued_by_consensus: List[str] = []
    degraded_by_upg: List[str] = []
    for r in records:
        tid = str(r.get("task_id") or "")
        r_pass = bool(r.get("passed"))
        c_pass = bool(r.get("core_paper_passed")) if "core_paper_passed" in r else r_pass
        ua = r.get("upgrade_attribution") or {}
        id_won = bool(ua.get("identity_shortcut_won", False))
        bok_idx = int(ua.get("best_of_k_selected_idx", 0) or 0)
        win_src = str(ua.get("winning_source") or "")
        if bool(r.get("security_blocked")) or str(r.get("refusal_kind") or "") == "SECURITY_VIOLATION":
            sec_blocked_cnt += 1
        if c_pass:
            core_passed_cnt += 1
        if c_pass or (id_won and r_pass):
            core_plus_id_cnt += 1
        if not c_pass and id_won and r_pass and tid:
            rescued_by_id.append(tid)
        if not c_pass and bok_idx >= 1 and r_pass and tid:
            rescued_by_bok.append(tid)
        if not c_pass and win_src == "dual_exec_consensus" and r_pass and tid:
            rescued_by_consensus.append(tid)
        if c_pass and not r_pass and tid:
            degraded_by_upg.append(tid)
    safe_denom = max(1, n - sec_blocked_cnt)
    paper_vs_software = {
        "core_paper_passed": core_passed_cnt,
        "core_paper_pass_rate": round(core_passed_cnt / denom, 4) if n else 0.0,
        "core_plus_identity_passed": core_plus_id_cnt,
        "core_plus_identity_pass_rate": round(core_plus_id_cnt / denom, 4) if n else 0.0,
        "full_upgraded_passed": passed,
        "full_upgraded_pass_rate": round(passed / denom, 4) if n else 0.0,
        "security_blocked_count": sec_blocked_cnt,
        "safety_adjusted_denom": n - sec_blocked_cnt,
        "safety_adjusted_pass_rate": round(passed / safe_denom, 4) if (n - sec_blocked_cnt) > 0 else 0.0,
        "safety_adjusted_core_pass_rate": round(core_passed_cnt / safe_denom, 4) if (n - sec_blocked_cnt) > 0 else 0.0,
        "rescued_by_identity_shortcut_ids": sorted(set(rescued_by_id)),
        "rescued_by_best_of_k_ids": sorted(set(rescued_by_bok)),
        "rescued_by_consensus_ids": sorted(set(rescued_by_consensus)),
        "degraded_by_upgrade_ids": sorted(set(degraded_by_upg)),
    }
    return {
        "n_tasks": n,
        "passed": passed,
        "pass_rate": round(passed / denom, 4) if n else 0.0,
        "acceptable": acceptable,
        "acceptable_rate": round(acceptable / denom, 4) if n else 0.0,
        "status_counts": status_counts,
        "certificate_tiers": cert_tiers,
        "certificate_precision": cert_precision,
        "paper_vs_software_breakdown": paper_vs_software,
        "refusal_kinds": refusal_kinds,
        "total_wall_s": round(float(total_wall_s), 3),
        "init_ms": init_d.get("init_ms") if isinstance(init_d, dict) else None,
        "latency_ms": {
            "mean_wall_ms": round(sum(wall_list) / denom, 2) if n else 0.0,
            "p50_wall_ms": _percentile(sorted_wall, 50.0) or 0.0,
            "p95_wall_ms": _percentile(sorted_wall, 95.0) or 0.0,
            "mean_llm_wall_ms": round(sum(llm_wall_list) / denom, 2) if n else 0.0,
            "mean_non_llm_wall_ms": round(sum(non_llm_wall_list) / denom, 2) if n else 0.0,
        },
        "layer_timings_mean_ms": layer_mean,
        "layer_timings_p50_ms": layer_p50,
        "tokens": {
            "total_prompt": tot_pt,
            "total_completion": tot_ct,
            "total_thoughts": tot_thoughts,
            "total_answer": tot_answer,
            "total_all": tot_all,
            "mean_prompt": round(tot_pt / denom, 2) if n else 0.0,
            "mean_completion": round(tot_ct / denom, 2) if n else 0.0,
            "mean_thoughts": round(tot_thoughts / denom, 2) if n else 0.0,
            "mean_answer": round(tot_answer / denom, 2) if n else 0.0,
            "mean_total": round(tot_all / denom, 2) if n else 0.0,
            "mean_tokens_per_sec": round(sum(tok_per_s_vals) / len(tok_per_s_vals), 2) if tok_per_s_vals else 0.0,
        },
        "llm_calls": {
            "total": tot_calls,
            "mean_per_task": round(tot_calls / denom, 2) if n else 0.0,
            "max_per_task": max(calls_list) if calls_list else 0,
        },
        "process_resources": {
            "peak_proc_rss_mb": _max_or_none(peak_rss_vals),
            "mean_proc_rss_mb": _mean_or_none(mean_rss_vals or peak_rss_vals),
            "hwm_mb": _max_or_none(hwm_vals),
            "peak_proc_vram_mb": _max_or_none(peak_vram_vals),
            "mean_proc_vram_mb": _mean_or_none(mean_vram_vals or peak_vram_vals),
            "torch_alloc_peak_mb": _max_or_none(torch_alloc_vals),
            "peak_proc_gpu_sm_pct": _max_or_none(sm_peak_vals),
            "mean_proc_gpu_sm_pct": _mean_or_none(sm_mean_vals),
            "peak_proc_gpu_mem_pct": _max_or_none(mem_u_peak_vals),
            "mean_proc_gpu_mem_pct": _mean_or_none(mem_u_mean_vals),
            "mean_proc_cpu_util_pct": _mean_or_none(cpu_util_vals),
            "total_cpu_s": round(tot_cpu_s, 3),
        },
    }


def sanitize_run_tag(raw_tag: Optional[str]) -> str:
    """Sanitize a user-provided run tag for safe filename suffixes."""
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", str(raw_tag or "").strip()).strip("_")
    return s


def audit_cold_branch_static_defects(
    code: str,
    language_driver: Any,
    *,
    universe_index: Any,
    coercion_graph: Any,
    lattice: Any,
    unit_algebra: Any = None,
    allow_external_open_world: bool = True,
) -> Dict[str, Any]:
    """
    Run STRATA's Judgment-2 static elaborator across all branches (including unexecuted
    cold branches) to measure static defect catch rate independently of runtime tests.
    """
    if not str(code or "").strip():
        return {
            "static_clean": False,
            "refusal_kind": "EMPTY_CODE",
            "diagnostics": ["Empty code."],
            "has_undefined_name": False,
            "has_security_violation": False,
            "defect_count": 1,
        }
    outcome = language_driver.elaborate_code(
        code,
        universe_index=universe_index,
        coercion_graph=coercion_graph,
        lattice=lattice,
        unit_algebra=unit_algebra,
        allow_external_open_world=allow_external_open_world,
    )
    diags = [str(d) for d in (getattr(outcome, "diagnostics", None) or ())]
    ref_kind = getattr(outcome, "refusal_kind", None)
    joined_low = " ".join(diags).lower()
    has_undef = (
        str(ref_kind or "").upper() == "UNDEFINED_NAME"
        or "undefined identifier" in joined_low
        or "undefined name" in joined_low
    )
    has_sec = (
        str(ref_kind or "").upper() == "SECURITY_VIOLATION"
        or "security violation" in joined_low
    )
    is_clean = bool(getattr(outcome, "ok", False))
    return {
        "static_clean": is_clean,
        "refusal_kind": ref_kind,
        "diagnostics": diags,
        "has_undefined_name": has_undef,
        "has_security_violation": has_sec,
        "defect_count": 0 if is_clean else max(1, len(diags)),
    }


__all__ = [
    "ProcessResourceMonitor",
    "audit_cold_branch_static_defects",
    "compute_run_summary",
    "get_process_tree_pids",
    "read_process_cpu_times",
    "read_process_tree_ram_mb",
    "read_process_vram_mb",
    "read_torch_cuda_mb",
    "read_total_gpu_vram_mb",
    "sanitize_run_tag",
]
