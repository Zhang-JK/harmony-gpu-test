"""algorithm.json loading and per-case resolution of dims, params and input shapes.

Every entry under "dims" and "params" is one of
    {"value": v}                      fixed
    {"range": [lo, hi], "align": k}   uniform; ints stay ints, a float bound makes it float
    {"choices": [a, b, ...]}          uniform pick
    {"expr": "W * 2 // 3"}            evaluated after dims (and earlier params) are drawn
Command-line overrides use the shorter forms  K=v | K=lo:hi | K=a,b,c | K==expr .
Input shapes are lists of ints or expressions over the dims and params.
"""

import json
import math
import os

from . import ALGO_DIR

SAFE_FUNCS = {"min": min, "max": max, "int": int, "round": round, "abs": abs, "ceil": math.ceil,
              "floor": math.floor}


def list_algorithms():
    out = []
    for name in sorted(os.listdir(ALGO_DIR)):
        if os.path.isfile(os.path.join(ALGO_DIR, name, "algorithm.json")):
            out.append(name)
    return out


def load(name):
    path = os.path.join(ALGO_DIR, name, "algorithm.json")
    if not os.path.isfile(path):
        raise SystemExit(f"unknown algorithm '{name}' (have: {', '.join(list_algorithms())})")
    with open(path, encoding="utf-8") as f:
        spec = json.load(f)
    spec.setdefault("dims", {})
    spec.setdefault("params", {})
    spec.setdefault("inputs", [])
    return spec


def _number(text):
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def parse_override(text):
    """'K=1:8' -> ('K', {"range": [1, 8]}) etc."""
    if "=" not in text:
        raise SystemExit(f"override '{text}' must look like KEY=VALUE")
    key, value = text.split("=", 1)
    key = key.strip()
    if value.startswith("="):
        return key, {"expr": value[1:]}
    if ":" in value:
        lo, hi = value.split(":", 1)
        return key, {"range": [_number(lo), _number(hi)]}
    if "," in value:
        return key, {"choices": [_number(v) for v in value.split(",")]}
    return key, {"value": _number(value)}


def evaluate(expr, scope):
    try:
        return eval(expr, {"__builtins__": {}}, {**SAFE_FUNCS, **scope})  # noqa: S307 (local, trusted spec)
    except Exception as e:
        raise SystemExit(f"cannot evaluate '{expr}' with {scope}: {e}") from e


def draw(entry, rng, scope):
    if not isinstance(entry, dict):
        return entry
    if "value" in entry:
        return entry["value"]
    if "choices" in entry:
        return rng.choice(entry["choices"])
    if "range" in entry:
        lo, hi = entry["range"]
        if isinstance(lo, float) or isinstance(hi, float):
            return rng.uniform(lo, hi)
        align = int(entry.get("align", 1))
        v = rng.randint(lo, hi)
        if align > 1:
            v = max(align, v // align * align)
        return v
    if "expr" in entry:
        return evaluate(entry["expr"], scope)
    raise SystemExit(f"bad spec entry {entry}")


def resolve(spec, rng, dim_overrides=None, param_overrides=None):
    """Returns (dims, params, inputs) for one case; inputs have a concrete 'shape'."""
    dims_spec = {**spec["dims"], **(dim_overrides or {})}
    params_spec = {**spec["params"], **(param_overrides or {})}
    scope = {}
    for key, entry in dims_spec.items():
        if not (isinstance(entry, dict) and "expr" in entry):
            scope[key] = draw(entry, rng, scope)
    for key, entry in dims_spec.items():
        if key not in scope:
            scope[key] = draw(entry, rng, scope)
    dims = dict(scope)
    params = {}
    for key, entry in params_spec.items():
        params[key] = draw(entry, rng, scope)
        scope[key] = params[key]
    inputs = []
    for inp in spec["inputs"]:
        shape = []
        for s in inp["shape"]:
            v = evaluate(s, scope) if isinstance(s, str) else s
            if int(v) != v or v < 1:
                raise SystemExit(f"input {inp['name']}: shape entry {s} = {v} is not a positive integer")
            shape.append(int(v))
        inputs.append({**inp, "shape": shape})
    return dims, params, inputs
