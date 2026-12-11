"""Building hgt_runner and running it on the host or on a HarmonyOS device over hdc."""

import os
import shlex
import shutil
import subprocess
import sys

from . import ROOT

DEFAULT_SDK = os.path.expanduser("~/software/command-line-tools/sdk/default/openharmony")
OPENCL_HEADERS_REPO = "https://gitcode.com/openharmony/third_party_opencl-headers.git"
OHOS_ABI = {"x86_64": "x86_64", "aarch64": "arm64-v8a"}
REMOTE_BASE = "/data/local/tmp/hgt"


def _tool(name, extra_dirs=()):
    found = shutil.which(name)
    if found:
        return found
    for d in extra_dirs:
        p = os.path.join(os.path.expanduser(d), name)
        if os.access(p, os.X_OK):
            return p
    raise SystemExit(f"'{name}' not found in PATH")


def sdk_dir():
    sdk = os.environ.get("OHOS_SDK", DEFAULT_SDK)
    if not os.path.isfile(os.path.join(sdk, "native/build/cmake/ohos.toolchain.cmake")):
        raise SystemExit(f"OHOS SDK not found at {sdk}; set OHOS_SDK to the SDK 'openharmony' directory")
    return sdk


def build(target, jobs=None, log=print):
    """target: 'host' or 'ohos-<x86_64|aarch64>'. Returns the build directory."""
    cmake = _tool("cmake", ["~/.local/bin"])
    headers = os.path.join(ROOT, "third_party/opencl-headers/opencl-headers-CL/CL/cl.h")
    if not os.path.isfile(headers):
        log("fetching OpenCL headers")
        subprocess.check_call(["git", "clone", "--depth", "1", OPENCL_HEADERS_REPO,
                               os.path.join(ROOT, "third_party/opencl-headers")])
    out = os.path.join(ROOT, "build", target)
    arch = "host" if target == "host" else target.split("-", 1)[1]
    args = [cmake, "-S", ROOT, "-B", out, "-DCMAKE_BUILD_TYPE=Release"]
    ff = os.path.join(ROOT, "build", f"ff-{arch}", "install")
    if os.path.isfile(os.path.join(ff, "lib/libswscale.a")):
        args.append(f"-DFFMPEG_ROOT={ff}")
    if target != "host":
        if arch not in OHOS_ABI:
            raise SystemExit(f"unknown target {target}")
        args += [f"-DCMAKE_TOOLCHAIN_FILE={sdk_dir()}/native/build/cmake/ohos.toolchain.cmake",
                 f"-DOHOS_ARCH={OHOS_ABI[arch]}", "-DOHOS_PLATFORM=OHOS"]
    if not os.path.isfile(os.path.join(out, "CMakeCache.txt")):
        subprocess.check_call(args, stdout=subprocess.DEVNULL)
    r = subprocess.run([cmake, "--build", out, "-j", str(jobs or os.cpu_count() or 4)],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode:
        sys.stderr.write(r.stdout)
        raise SystemExit(f"build of {target} failed")
    log(f"built {out}/hgt_runner")
    return out


def _stream(cmd, env=None, cwd=None):
    """Runs cmd, echoing its output; returns (rc, output)."""
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=cwd)
    lines = []
    for line in p.stdout:
        line = line.replace("\r", "")
        lines.append(line)
        sys.stderr.write(line)
    return p.wait(), "".join(lines)


class HostTarget:
    """Runs on this machine; sources build/pocl-env.sh (tools/setup_host_opencl.sh) if present."""

    name = "host"
    build_target = "host"

    def __init__(self):
        self.env = dict(os.environ)
        pocl = os.path.join(ROOT, "build/pocl-env.sh")
        if os.path.isfile(pocl):
            out = subprocess.check_output(["bash", "-c", f". {shlex.quote(pocl)} && env -0"])
            self.env = dict(kv.split("=", 1) for kv in out.decode().split("\0") if "=" in kv)

    def describe(self):
        return "host " + os.uname().machine

    def run(self, bin_dir, work_dir, runner_args, wrap, keep_remote):
        cmd = shlex.split(wrap) if wrap else []
        cmd += [os.path.join(bin_dir, "hgt_runner")] + runner_args
        rc, _ = _stream(cmd, env=self.env, cwd=work_dir)
        return rc


class HdcTarget:
    """A HarmonyOS phone or emulator; data is pushed to REMOTE_BASE/<run id>."""

    name = "device"

    def __init__(self, serial=None, server=None):
        """server: 'IP:PORT' of a remote hdc server (hdc -s), i.e. a device attached to another machine."""
        self.hdc = _tool("hdc", [os.path.join(os.environ.get("OHOS_SDK", DEFAULT_SDK), "toolchains")])
        self.server = server or os.environ.get("HGT_HDC_SERVER") or None
        server_args = ["-s", self.server] if self.server else []
        r = subprocess.run([self.hdc] + server_args + ["list", "targets"], capture_output=True, text=True)
        targets = [t for t in r.stdout.split() if t != "[Empty]"]
        where = f" on hdc server {self.server}" if self.server else ""
        if r.returncode or any(w in r.stdout + r.stderr for w in ("[Fail]", "Connect server failed")):
            raise SystemExit(f"hdc list targets{where} failed: {(r.stdout + r.stderr).strip()}")
        if not targets:
            raise SystemExit(f"hdc: no device connected{where} (start the emulator or plug in the phone)")
        if serial is None and len(targets) > 1:
            raise SystemExit(f"several hdc targets{where} ({', '.join(targets)}); pick one with -t")
        if serial is not None and serial not in targets:
            raise SystemExit(f"hdc target {serial} not found{where} (have: {', '.join(targets)})")
        self.serial = serial or targets[0]
        self.base = [self.hdc] + server_args + ["-t", self.serial]
        machine = self.shell_output("uname -m").strip()
        if machine not in OHOS_ABI:
            raise SystemExit(f"unsupported device arch '{machine}'")
        self.arch = machine
        self.build_target = f"ohos-{machine}"

    def describe(self):
        return f"hdc {self.serial}{' via ' + self.server if self.server else ''} ({self.arch})"

    def shell_output(self, cmd):
        r = subprocess.run(self.base + ["shell", cmd], capture_output=True, text=True)
        return r.stdout.replace("\r", "")

    def shell(self, cmd):
        """Runs cmd on the device, streaming output; returns its exit code (hdc itself drops it)."""
        rc, out = _stream(self.base + ["shell", f"{cmd}; echo __hgt_rc=$?"])
        for line in reversed(out.splitlines()):
            if line.startswith("__hgt_rc="):
                return int(line.split("=", 1)[1])
        return 255

    def _file(self, op, a, b):
        r = subprocess.run(self.base + ["file", op, a, b], capture_output=True, text=True)
        text = (r.stdout + r.stderr).replace("\r", "")
        if r.returncode or "[Fail]" in text:
            raise SystemExit(f"hdc file {op} {a} {b} failed: {text.strip()}")

    def run(self, bin_dir, work_dir, runner_args, wrap, keep_remote):
        run_id = os.path.basename(os.path.normpath(work_dir))
        remote = f"{REMOTE_BASE}/{run_id}"
        self.shell_output(f"rm -rf {remote} && mkdir -p {remote} {REMOTE_BASE}/cl_cache")
        self._file("send", os.path.join(bin_dir, "hgt_runner"), f"{REMOTE_BASE}/hgt_runner")
        self._file("send", os.path.join(work_dir, "data"), f"{remote}/data")
        args = " ".join(shlex.quote(a) for a in runner_args)
        rc = self.shell(f"chmod +x {REMOTE_BASE}/hgt_runner && cd {remote} && "
                        f"{wrap + ' ' if wrap else ''}{REMOTE_BASE}/hgt_runner {args}")
        try:
            self._file("recv", f"{remote}/results.json", os.path.join(work_dir, "results.json"))
            if "--save-outputs" in runner_args and self.shell_output(f"ls {remote}/outputs 2>/dev/null").strip():
                self._file("recv", f"{remote}/outputs", os.path.join(work_dir, "outputs"))
        finally:
            if not keep_remote:
                self.shell_output(f"rm -rf {remote}")
        return rc
