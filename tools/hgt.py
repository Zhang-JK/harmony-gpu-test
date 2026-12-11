#!/usr/bin/env python3
"""HarmonyOS GPU-vs-CPU image-processing test driver.

    tools/hgt.py list
    tools/hgt.py gen    ALGO --count 8 -o DIR [--seed S] [--dim W=640:1920] [--param radius=3]
    tools/hgt.py build  [--target host|device|ohos-x86_64|ohos-aarch64]
    tools/hgt.py run    ALGO --count 8 [--target auto|host|device] [-s IP:PORT] [-t SERIAL] [runner options]
    tools/hgt.py report results/<run>[/results.json]

`run` builds hgt_runner for the target, generates the random cases on the host, pushes runner
and data to the device (/data/local/tmp/hgt/<run>), runs CPU and GPU on every case, pulls
results.json back and writes results/<run>/{results.json,summary.csv,data/}.
"""

import argparse
import os
import shutil
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hgtlib import ROOT, datagen, device, report, spec  # noqa: E402


def _overrides(items):
    return dict(spec.parse_override(i) for i in items or [])


def add_gen_args(p):
    p.add_argument("--count", "-n", type=int, default=4, help="number of random cases (default 4)")
    p.add_argument("--seed", type=int, help="base seed (default: time based, printed)")
    p.add_argument("--dim", action="append", metavar="K=V",
                   help="override a dim: K=v | K=lo:hi | K=a,b,c | K==expr (repeatable)")
    p.add_argument("--param", action="append", metavar="K=V", help="override a param, same forms as --dim")
    p.add_argument("--pattern", default="mixed", choices=list(datagen.PATTERNS) + ["any"],
                   help="u8 image/video content (default mixed; 'any' picks one per input)")


def cmd_list(_):
    for name in spec.list_algorithms():
        s = spec.load(name)
        print(f"{name}: {s.get('description', '')}")
        for kind in ("dims", "params"):
            if s[kind]:
                print(f"  {kind:6} " + ", ".join(f"{k}={v}" for k, v in s[kind].items()))
        for i in s["inputs"]:
            print(f"  input  {i['name']}: {i.get('kind', 'vector')} {i['dtype']} {i['shape']}")
    return 0


def _seed(args):
    if args.seed is None:
        args.seed = int(time.time()) % 1000000
    return args.seed


def cmd_gen(args):
    datagen.generate(args.algo, args.out, args.count, _seed(args), _overrides(args.dim), _overrides(args.param),
                     args.pattern)
    print(f"seed {args.seed}")
    return 0


def _target(args):
    t = args.target
    if t == "auto":
        try:
            return device.HdcTarget(args.serial, args.hdc_server)
        except SystemExit as e:
            print(f"no device ({e}); running on the host", file=sys.stderr)
            return device.HostTarget()
    return device.HostTarget() if t == "host" else device.HdcTarget(args.serial, args.hdc_server)


def cmd_build(args):
    if args.target in ("host", "ohos-x86_64", "ohos-aarch64"):
        device.build(args.target)
    else:
        device.build(_target(args).build_target)
    return 0


def runner_args(args, target):
    a = ["--algo", args.algo, "--data", "data", "--json", "results.json", "--iters", str(args.iters),
         "--warmup", str(args.warmup), "--threads", str(args.threads), "--backends", args.backends,
         "--gpu-mode", args.gpu_mode, "--local", args.local]
    cache = os.path.join(ROOT, "build", "cl_cache") if target.name == "host" else f"{device.REMOTE_BASE}/cl_cache"
    if not args.no_cl_cache:
        if target.name == "host":
            os.makedirs(cache, exist_ok=True)
        a += ["--cl-cache", cache]
    for opt in ("cl_lib", "cl_options", "emu_threads", "tol_max_abs", "tol_mismatch"):
        v = getattr(args, opt)
        if v is not None:
            a += ["--" + opt.replace("_", "-"), str(v)]
    if args.save_outputs or args.save_all:
        a += ["--save-outputs", "outputs"] + (["--save-all"] if args.save_all else [])
    return a


def cmd_run(args):
    spec.load(args.algo)
    target = _target(args)
    print(f"target: {target.describe()}", file=sys.stderr)
    bin_dir = os.path.join(ROOT, "build", target.build_target)
    if not args.no_build:
        bin_dir = device.build(target.build_target, log=lambda m: print(m, file=sys.stderr))
    if not os.path.isfile(os.path.join(bin_dir, "hgt_runner")):
        raise SystemExit(f"{bin_dir}/hgt_runner missing (drop --no-build)")

    run_id = args.name or f"{args.algo}-{target.build_target}-{time.strftime('%Y%m%d-%H%M%S')}"
    work = os.path.join(ROOT, "results", run_id)
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    data = os.path.join(work, "data")
    if args.data:
        shutil.copytree(args.data, data)
        print(f"using cases from {args.data}", file=sys.stderr)
    else:
        datagen.generate(args.algo, data, args.count, _seed(args), _overrides(args.dim), _overrides(args.param),
                         args.pattern, log=lambda m: print(m, file=sys.stderr))
        print(f"seed {args.seed}", file=sys.stderr)

    rc = target.run(bin_dir, work, runner_args(args, target), args.wrap, args.keep_remote)
    results_path = os.path.join(work, "results.json")
    if not os.path.isfile(results_path):
        raise SystemExit(f"runner exited with {rc} and produced no results.json")
    results = report.load(results_path)
    report.print_summary(results)
    report.write_csv(results, os.path.join(work, "summary.csv"))
    if not args.keep_data:
        shutil.rmtree(data)
    print(f"results: {work}")
    return rc


def cmd_report(args):
    path = args.path
    if os.path.isdir(path):
        path = os.path.join(path, "results.json")
    results = report.load(path)
    report.print_summary(results)
    if args.csv:
        report.write_csv(results, args.csv)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("list", help="list algorithms and their data specs").set_defaults(fn=cmd_list)

    p = sub.add_parser("gen", help="generate random cases on the host")
    p.add_argument("algo")
    p.add_argument("-o", "--out", required=True)
    add_gen_args(p)
    p.set_defaults(fn=cmd_gen)

    def add_target(p, choices):
        p.add_argument("--target", default="auto", choices=choices,
                       help="auto = the hdc device if one is connected, else the host")
        p.add_argument("-t", "--serial", help="hdc target (needed when several are connected)")
        p.add_argument("-s", "--hdc-server", metavar="IP:PORT",
                       help="remote hdc server the device is attached to (hdc -s); env HGT_HDC_SERVER")

    p = sub.add_parser("build", help="build hgt_runner")
    add_target(p, ["auto", "host", "device", "ohos-x86_64", "ohos-aarch64"])
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("run", help="generate, push, run CPU vs GPU, report")
    p.add_argument("algo")
    add_target(p, ["auto", "host", "device"])
    add_gen_args(p)
    p.add_argument("--data", help="reuse cases from a `gen` directory instead of generating")
    p.add_argument("--name", help="run name (default <algo>-<target>-<time>)")
    p.add_argument("--iters", type=int, default=5, help="timed iterations per case and backend (default 5)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--threads", type=int, default=1, help="CPU threads, 0 = all cores (default 1)")
    p.add_argument("--backends", default="cpu,gpu")
    p.add_argument("--gpu-mode", default="auto", choices=["auto", "opencl", "emu"],
                   help="auto = OpenCL if a driver loads, else kernels emulated on the CPU")
    p.add_argument("--local", default="32x2x1", help="OpenCL work-group size (default 32x2x1)")
    p.add_argument("--cl-lib", help="OpenCL library path on the target")
    p.add_argument("--cl-options", help="extra OpenCL build options")
    p.add_argument("--no-cl-cache", action="store_true", help="do not cache compiled kernel binaries")
    p.add_argument("--emu-threads", type=int, help="threads for the emulated GPU (default all cores)")
    p.add_argument("--tol-max-abs", type=float, help="override the algorithm's tolerance")
    p.add_argument("--tol-mismatch", type=float, help="override the allowed mismatch ratio")
    p.add_argument("--save-outputs", action="store_true", help="pull CPU/GPU outputs of failing cases")
    p.add_argument("--save-all", action="store_true", help="pull CPU/GPU outputs of every case")
    p.add_argument("--wrap", help="command prefix on the target, e.g. 'hiperf stat -e hw-cpu-cycles --'")
    p.add_argument("--keep-remote", action="store_true", help="keep data on the device after the run")
    p.add_argument("--keep-data", action="store_true", help="keep generated data in results/<run>/data")
    p.add_argument("--no-build", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("report", help="re-print a run's summary")
    p.add_argument("path", help="results/<run> or a results.json")
    p.add_argument("--csv", help="also write a CSV summary")
    p.set_defaults(fn=cmd_report)

    args = ap.parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
