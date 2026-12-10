"""Timeline report from a TC_TRACE file: wall time, GPU busy time (union of command-buffer execution windows) and
its share, GPU idle gaps, time per CPU phase and per GPU command-buffer kind, handoffs (GPU waits) per row step,
and a per-step breakdown for the busiest steps. Usage: trace_report.py TRACE.jsonl"""
import json, sys
from collections import defaultdict
import numpy as np
E = [json.loads(l) for l in open(sys.argv[1])]
t0 = min(e["t0"] for e in E); t1 = max(e["t1"] for e in E)
gpu = sorted((e["t0"], e["t1"]) for e in E if e["k"].startswith("gpu_") and e["t1"] > e["t0"] > 0)
busy = 0; cur = None; gaps = []
for a, b in gpu:
    if cur is None: cur = [a, b]; continue
    if a <= cur[1]: cur[1] = max(cur[1], b)
    else: busy += cur[1] - cur[0]; gaps.append(a - cur[1]); cur = [a, b]
if cur: busy += cur[1] - cur[0]
wall = t1 - t0
print(f"wall {wall:.2f} s; GPU busy {busy:.2f} s ({100 * busy / wall:.0f}%); idle {wall - busy:.2f} s in {len(gaps)} gaps "
      f"(median {1e3 * np.median(gaps):.2f} ms, p90 {1e3 * np.quantile(gaps, .9):.2f} ms)" if gaps else f"wall {wall:.2f}")
by = defaultdict(lambda: [0.0, 0])
for e in E: by[e["k"]][0] += e["t1"] - e["t0"]; by[e["k"]][1] += 1
print("time per kind (summed over threads; CPU phases overlap across photo groups):")
for k, (s, c) in sorted(by.items(), key=lambda kv: -kv[1][0]): print(f"  {k:22s} {s:7.2f} s  {c:6d} events  {1e3 * s / c:7.2f} ms each")
steps = {e["step"] for e in E if e["step"] >= 0}; waits = by["cpu_stage1_call"][1] + by["cpu_tail_call"][1]
print(f"row steps {len(steps)} (x photo groups); GPU round trips {waits} = {waits / max(len(steps), 1):.1f} per step per run")
gk = [e for e in E if e["k"].startswith("gpu_")]
for k in ("gpu_trunk", "gpu_stage1", "gpu_tail"):
    d = np.array([e["t1"] - e["t0"] for e in gk if e["k"] == k])
    if len(d): print(f"  {k:12s} GPU execution median {1e3 * np.median(d):.2f} ms, p90 {1e3 * np.quantile(d, .9):.2f} ms")
call = np.array([e["t1"] - e["t0"] for e in E if e["k"] == "cpu_stage1_call"]); gs1 = np.array([e["t1"] - e["t0"] for e in gk if e["k"] == "gpu_stage1"])
if len(call) and len(gs1): print(f"stage-1 round trip: CPU sees {1e3 * np.median(call):.2f} ms median vs GPU executes {1e3 * np.median(gs1):.2f} ms -> overhead {1e3 * (np.median(call) - np.median(gs1)):.2f} ms per trip")
