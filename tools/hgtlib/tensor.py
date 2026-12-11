"""The .hgt tensor file shared with core/tensor.c.

64-byte little-endian header, then raw row-major data:
    0 "HGT1" | 4 u32 dtype | 8 u32 ndim | 12 u32 reserved | 16 u64 dims[6]
"""

import struct

MAGIC = b"HGT1"
MAX_DIMS = 6
# name -> (code, element size, struct/array typecode)
DTYPES = {
    "u8": (0, 1, "B"),
    "i8": (1, 1, "b"),
    "u16": (2, 2, "H"),
    "i16": (3, 2, "h"),
    "u32": (4, 4, "I"),
    "i32": (5, 4, "i"),
    "f32": (6, 4, "f"),
}
DTYPE_BY_CODE = {v[0]: k for k, v in DTYPES.items()}
INTEGER_RANGES = {
    "u8": (0, 255),
    "i8": (-128, 127),
    "u16": (0, 65535),
    "i16": (-32768, 32767),
    "u32": (0, 2**32 - 1),
    "i32": (-(2**31), 2**31 - 1),
}


def elements(dims):
    n = 1
    for d in dims:
        n *= d
    return n


def write(path, dtype, dims, data):
    if dtype not in DTYPES:
        raise ValueError(f"unknown dtype {dtype}")
    if not 1 <= len(dims) <= MAX_DIMS:
        raise ValueError(f"{len(dims)} dims, expected 1..{MAX_DIMS}")
    expected = elements(dims) * DTYPES[dtype][1]
    if len(data) != expected:
        raise ValueError(f"{path}: {len(data)} bytes of data, shape {dims} {dtype} needs {expected}")
    padded = list(dims) + [0] * (MAX_DIMS - len(dims))
    header = MAGIC + struct.pack("<III6Q", DTYPES[dtype][0], len(dims), 0, *padded)
    with open(path, "wb") as f:
        f.write(header)
        f.write(data)


def read(path):
    with open(path, "rb") as f:
        header = f.read(64)
        if len(header) != 64 or header[:4] != MAGIC:
            raise ValueError(f"{path}: not a .hgt file")
        code, ndim, _ = struct.unpack_from("<III", header, 4)
        dims = list(struct.unpack_from("<6Q", header, 16))[:ndim]
        return DTYPE_BY_CODE[code], dims, f.read()
