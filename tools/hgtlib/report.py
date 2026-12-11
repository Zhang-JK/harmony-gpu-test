"""Summaries of a hgt_runner results.json: a console table, per-stage profile and summary.csv."""

import csv
import json


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _ms(v):
    return "-" if v is None else f"{v:.3f}"


def _x(v):
    return "-" if v is None else f"x{v:.2f}"


def _median(run):
    return (run or {}).get("wall_ms", {}).get("median")


def _shape(case):
    return " ".join(f"{i['name']}:" + "x".join(str(d) for d in i["shape"]) for i in case.get("inputs", []))


def _kernel_ms(run):
    stages = (run or {}).get("stages", {})
    ks = [v for k, v in stages.items() if k.startswith("kernel:") or k == "gpu_wait"]
    return sum(ks) if ks else None


def _verdict(case):
    if "error" in case:
        return "ERROR"
    for side in ("cpu", "gpu"):
        if side in case and not case[side].get("ok", False):
            return f"{side.upper()} ERROR"
    if "compare" not in case:
        return "-"
    return "PASS" if case["compare"]["pass"] else "FAIL"


def rows(results):
    out = []
    for c in results["cases"]:
        cpu, gpu = c.get("cpu"), c.get("gpu")
        cmp_outputs = (c.get("compare") or {}).get("outputs", [])
        max_abs = max((o["max_abs"] for o in cmp_outputs if o.get("max_abs") is not None), default=None)
        mism = sum(o.get("mismatches", 0) for o in cmp_outputs)
        elems = sum(o.get("elements", 0) for o in cmp_outputs)
        psnr = [o["psnr_db"] for o in cmp_outputs if o.get("psnr_db") is not None]
        gstages = (gpu or {}).get("stages", {})
        out.append({
            "case": c["id"],
            "inputs": _shape(c),
            "params": " ".join(f"{k}={v}" for k, v in c.get("params", {}).items()),
            "cpu_ms": _median(cpu),
            "cpu_time_ms": (cpu or {}).get("cpu_time_ms", {}).get("median"),
            "gpu_ms": _median(gpu),
            "gpu_kernel_ms": _kernel_ms(gpu),
            "gpu_upload_ms": gstages.get("upload"),
            "gpu_download_ms": gstages.get("download"),
            "gpu_prepare_ms": (gpu or {}).get("prepare_ms"),
            "speedup": c.get("speedup"),
            "speedup_kernel_only": c.get("speedup_kernel_only"),
            "max_abs": max_abs,
            "mismatches": mism,
            "elements": elems,
            "min_psnr_db": min(psnr) if psnr else None,
            "result": _verdict(c),
            "error": c.get("error") or (cpu or {}).get("error") or (gpu or {}).get("error") or "",
        })
    return out


def stage_profile(results, side):
    """Mean over cases of each stage's per-case median."""
    acc = {}
    for c in results["cases"]:
        for k, v in (c.get(side) or {}).get("stages", {}).items():
            if v is not None:
                acc.setdefault(k, []).append(v)
    return {k: sum(v) / len(v) for k, v in acc.items()}


def print_summary(results, out=print):
    cfg = results["config"]
    gpu = results.get("gpu")
    out(f"\nalgorithm {results['algorithm']}: iters {cfg['iters']} (+{cfg['warmup']} warmup), "
        f"cpu threads {cfg['cpu_threads']}/{cfg['cpu_online']}, local {'x'.join(map(str, cfg['local']))}, "
        f"tolerance max_abs {cfg['tolerance']['max_abs']} mismatch {cfg['tolerance']['mismatch_ratio']}")
    if gpu:
        out(f"gpu: {gpu['description']}" + (" [EMULATED on CPU]" if gpu["emulated"] else ""))
        out(f"     open {_ms(gpu.get('open_ms'))} ms, compile {_ms(gpu.get('compile_ms'))} ms, "
            f"binary cache {gpu['cache_hits']} hit / {gpu['cache_misses']} miss")
    header = ["case", "inputs", "params", "cpu ms", "gpu ms", "kernels", "up", "down", "speedup", "kern-only",
              "max|d|", "mismatch", "result"]
    table = []
    for r in rows(results):
        table.append([r["case"], r["inputs"], r["params"][:56], _ms(r["cpu_ms"]), _ms(r["gpu_ms"]),
                      _ms(r["gpu_kernel_ms"]), _ms(r["gpu_upload_ms"]), _ms(r["gpu_download_ms"]),
                      _x(r["speedup"]), _x(r["speedup_kernel_only"]),
                      "-" if r["max_abs"] is None else f"{r['max_abs']:.3g}",
                      f"{r['mismatches']}/{r['elements']}", r["result"] + (f" {r['error']}" if r["error"] else "")])
    widths = [max(len(str(x)) for x in col) for col in zip(header, *table)]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    out("")
    out(fmt.format(*header))
    for t in table:
        out(fmt.format(*t))
    for side in ("cpu", "gpu"):
        prof = stage_profile(results, side)
        if prof:
            out(f"{side} stages (mean of per-case medians, ms): "
                + ", ".join(f"{k} {v:.3f}" for k, v in sorted(prof.items(), key=lambda kv: -kv[1])))
    s = results["summary"]
    out(f"\n{s['cases']} case(s): {s['passed']} pass, {s['failed']} fail, {s['errors']} error; "
        f"peak RSS {results.get('peak_rss_kb', 0) / 1024:.1f} MB")


def write_csv(results, path):
    rs = rows(results)
    if not rs:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rs[0].keys()))
        w.writeheader()
        w.writerows(rs)
