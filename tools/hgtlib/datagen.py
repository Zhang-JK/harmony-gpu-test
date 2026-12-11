"""Random test-case generation.

A case directory holds one <input>.hgt per spec input plus params.txt (key=value lines);
the data set root also gets manifest.json describing every case.

Input kinds: "image" [H, W(, C)], "video" [T, H, W(, C)], "vector" [N] (or any shape).
u8 images/videos get structured patterns; everything else is uniform random in "range"
(default: the full integer range, or [0, 1) for f32).
"""

import json
import os
import random
import shutil
from array import array

from . import spec as specmod
from . import tensor

PATTERNS = ("random", "gradient", "checker", "mixed")
_SHIFT = [bytes((v + s) & 255 for v in range(256)) for s in range(256)]


def _scale_table(lo, hi):
    return bytes(lo + v * (hi - lo + 1) // 256 for v in range(256))


def _gradient_rows(h, w, c, rng):
    gx = rng.choice([1, 2, 3])
    base = bytes((x * gx * 255 // max(w - 1, 1) + ch * 85) & 255 for x in range(w) for ch in range(c))
    gy = rng.choice([0, 1, 2])
    return [base.translate(_SHIFT[(y * gy * 255 // max(h - 1, 1)) & 255]) for y in range(h)]


def _checker_rows(h, w, c, rng):
    b = rng.choice([1, 2, 4, 8, 16])
    lo, hi = rng.choice([(16, 235), (0, 255)])
    even = bytes(hi if (x // b) & 1 else lo for x in range(w) for _ in range(c))
    odd = even.translate(bytes(lo + hi - v if v in (lo, hi) else v for v in range(256)))
    return [odd if (y // b) & 1 else even for y in range(h)]


def _random_rows(h, w, c, rng):
    return [rng.randbytes(w * c) for _ in range(h)]


def image_rows_u8(h, w, c, pattern, rng):
    """List of h rows (bytes of w*c) for one u8 image."""
    if pattern == "gradient":
        return _gradient_rows(h, w, c, rng)
    if pattern == "checker":
        return _checker_rows(h, w, c, rng)
    if pattern == "random":
        return _random_rows(h, w, c, rng)
    if pattern != "mixed":
        raise SystemExit(f"unknown pattern {pattern}")
    # Quadrants: gradient | checker / noise | 1px 0-255 stripes (clipping and ringing stress).
    split = (w // 2) * c
    grad, chk = _gradient_rows(h, w, c, rng), _checker_rows(h, w, c, rng)
    stripes = bytes(255 if x & 1 else 0 for x in range(w) for _ in range(c))
    rows = []
    for y in range(h):
        if y < h // 2:
            rows.append(grad[y][:split] + chk[y][split:])
        else:
            rows.append(rng.randbytes(split) + stripes[split:])
    return rows


def _int_random(n, dtype, lo, hi, rng):
    full = tensor.INTEGER_RANGES[dtype]
    size = tensor.DTYPES[dtype][1]
    if (lo, hi) == full:
        return rng.randbytes(n * size)
    if size == 1 and dtype == "u8":
        return rng.randbytes(n).translate(_scale_table(lo, hi))
    a = array(tensor.DTYPES[dtype][2], (rng.randint(lo, hi) for _ in range(n)))
    return a.tobytes()


def generate_input(inp, rng, pattern):
    dtype, shape, kind = inp["dtype"], inp["shape"], inp.get("kind", "vector")
    if dtype not in tensor.DTYPES:
        raise SystemExit(f"input {inp['name']}: unknown dtype {dtype}")
    n = tensor.elements(shape)
    rng_lo_hi = inp.get("range")
    if dtype == "f32":
        lo, hi = rng_lo_hi or (0.0, 1.0)
        return array("f", (rng.uniform(lo, hi) for _ in range(n))).tobytes()
    lo, hi = rng_lo_hi or tensor.INTEGER_RANGES[dtype]
    pat = inp.get("pattern", pattern)
    if pat == "any":
        pat = rng.choice(PATTERNS)
    if dtype != "u8" or kind not in ("image", "video") or pat == "random":
        return _int_random(n, dtype, lo, hi, rng)

    table = None if (lo, hi) == (0, 255) else _scale_table(lo, hi)
    if kind == "image":
        h, w = shape[0], shape[1]
        c = tensor.elements(shape[2:])
        data = b"".join(image_rows_u8(h, w, c, pat, rng))
    else:
        # Frames are windows sliding over one wider image, so consecutive frames correlate.
        t, h, w = shape[0], shape[1], shape[2]
        c = tensor.elements(shape[3:])
        dx = rng.randint(1, 4)
        rows = image_rows_u8(h, w + (t - 1) * dx, c, pat, rng)
        data = b"".join(row[f * dx * c:(f * dx + w) * c] for f in range(t) for row in rows)
    return data.translate(table) if table else data


def _fmt(v):
    return repr(v) if isinstance(v, float) else str(v)


def generate(algo, out_dir, count, seed, dim_overrides=None, param_overrides=None, pattern="mixed",
             log=print):
    spec = specmod.load(algo)
    if os.path.isdir(out_dir):
        shutil.rmtree(out_dir)
    os.makedirs(out_dir)
    manifest = {"algorithm": algo, "seed": seed, "pattern": pattern, "cases": []}
    total = 0
    for i in range(count):
        rng = random.Random(f"{seed}:{i}")
        dims, params, inputs = specmod.resolve(spec, rng, dim_overrides, param_overrides)
        case_id = f"case_{i:04d}"
        case_dir = os.path.join(out_dir, case_id)
        os.makedirs(case_dir)
        meta = []
        for inp in inputs:
            data = generate_input(inp, rng, pattern)
            tensor.write(os.path.join(case_dir, inp["name"] + ".hgt"), inp["dtype"], inp["shape"], data)
            total += len(data)
            meta.append({"name": inp["name"], "dtype": inp["dtype"], "shape": inp["shape"]})
        with open(os.path.join(case_dir, "params.txt"), "w", encoding="utf-8") as f:
            for k, v in params.items():
                f.write(f"{k}={_fmt(v)}\n")
        manifest["cases"].append({"id": case_id, "dims": dims, "params": params, "inputs": meta})
        log(f"  {case_id}: " + " ".join(f"{m['name']}{m['shape']}" for m in meta)
            + (" " + " ".join(f"{k}={_fmt(v)}" for k, v in params.items()) if params else ""))
    with open(os.path.join(out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1)
    log(f"generated {count} case(s), {total / 1e6:.1f} MB -> {out_dir}")
    return manifest
