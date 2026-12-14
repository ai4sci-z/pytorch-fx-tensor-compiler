"""Attribute warm Qwen decode time using the PyTorch profiler CUDA trace."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory


_GPU_CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset"}
_RUNTIME_CATEGORIES = {"cuda_runtime", "cuda_driver"}


def _kernel_family(category, name):
    if category != "kernel":
        return "memory_operation"
    name = name.lower()
    if name.startswith("_gemv"):
        return "minicompiler_gemv"
    if any(fragment in name for fragment in ("flash_fwd", "fmha", "attention", "softmax")):
        return "attention_or_softmax"
    if any(fragment in name for fragment in ("cublas", "gemm", "gemv", "splitkreduce")):
        return "linear_algebra"
    if name.startswith("triton_") or "rmsnorm" in name:
        return "triton_generated_or_norm"
    return "other"


def _add_event(totals, name, duration):
    entry = totals.setdefault(name, {"count": 0, "total_us": 0.0})
    entry["count"] += 1
    entry["total_us"] += duration


def _summarize(events, steps):
    intervals = []
    families = {}
    kernel_names = {}
    launch_apis = {}
    kernel_count = 0
    for event in events:
        if event.get("ph") != "X":
            continue
        category, name = event.get("cat"), event["name"]
        if category in _GPU_CATEGORIES:
            start, duration = event["ts"], event["dur"]
            intervals.append((start, start + duration))
            _add_event(families, _kernel_family(category, name), duration)
            if category == "kernel":
                kernel_count += 1
                _add_event(kernel_names, name, duration)
        if category in _RUNTIME_CATEGORIES and "Launch" in name:
            _add_event(launch_apis, name, event["dur"])

    if not kernel_count:
        raise RuntimeError("The profiler captured no CUDA kernels")

    intervals.sort()
    first, end = intervals[0]
    internal_gap_us = 0.0
    largest_gap_us = 0.0
    gap_count = 0
    for start, stop in intervals[1:]:
        if start > end:
            gap = start - end
            gap_count += 1
            internal_gap_us += gap
            largest_gap_us = max(largest_gap_us, gap)
        end = max(end, stop)
    span_us = end - first
    active_us = span_us - internal_gap_us
    kernels = sorted(
        ({"name": name, **stats} for name, stats in kernel_names.items()),
        key=lambda item: (-item["total_us"], item["name"]),
    )
    return {
        "decode_steps": steps,
        "kernel_count": kernel_count,
        "kernel_count_per_token": kernel_count / steps,
        "gpu_active_us_per_token": active_us / steps,
        "gpu_span_us_per_token": span_us / steps,
        "gpu_internal_gap_us_per_token": internal_gap_us / steps,
        "gpu_internal_gap_count": gap_count,
        "gpu_largest_internal_gap_us": largest_gap_us,
        "gpu_activity_fraction": active_us / span_us,
        "name_based_cuda_families": families,
        "cuda_launch_api_events": launch_apis,
        "cuda_kernels": kernels,
    }


def profile_decode(step, *, steps, trace_path=None):
    """Sample consecutive warm calls to step(index) after prefill.

    CUDA activity spans the first through last device event in the capture.
    Overlaps count once in the activity and gap metrics.
    """
    import torch

    if steps < 1:
        raise ValueError("Profiling requires at least one decode step")
    torch.cuda.synchronize()
    activities = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    with torch.profiler.profile(activities=activities) as profiler:
        for index in range(steps):
            step(index)
        torch.cuda.synchronize()

    if trace_path is not None:
        trace = Path(trace_path)
        profiler.export_chrome_trace(str(trace))
        return _summarize(json.loads(trace.read_text())["traceEvents"], steps)
    with TemporaryDirectory() as temporary:
        trace = Path(temporary) / "decode.json"
        profiler.export_chrome_trace(str(trace))
        return _summarize(json.loads(trace.read_text())["traceEvents"], steps)
