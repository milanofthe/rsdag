"""Compile a diode network as one Verilog-A device and evaluate it through OSDI."""

import ctypes as ct
import os
from pathlib import Path
import subprocess

import numpy as np

from models import parents


def build(n, tree, work):
    work = work.resolve()
    source = work / f"diodes{int(tree)}.va"
    device = source.with_suffix(".osdi")
    library = source.with_suffix(".so")
    nodes = ", ".join(f"v{i}" for i in range(n))
    with source.open("w") as f:
        print('`include "disciplines.vams"', file=f)
        print(f"module chain({nodes});\ninout {nodes};\nelectrical {nodes};", file=f)
        print("analog begin", file=f)
        for i in range(n):
            print(f"  I(v{i}) <+ 1e-3 * V(v{i});", file=f)
        for i, p in enumerate(parents(n, tree)):
            pair = f"v{p}, v{i+1}"
            print(f"  I({pair}) <+ 1e-12 * (exp(40.0 * V({pair})) - 1.0);", file=f)
        print("end\nendmodule", file=f)

    subprocess.run([os.environ["OPENVAF"], source, "-o", device], check=True)
    subprocess.run([os.getenv("CC", "cc"), "-O3", "-fPIC", "-shared",
                    Path(__file__).with_name("osdi.c"), device, "-lm", "-o", library], check=True)
    lib = ct.CDLL(str(library))
    lib.setup.argtypes = [ct.c_uint32]
    if lib.setup(n):
        raise RuntimeError("OSDI 0.4 diode network setup failed")
    pointer = ct.POINTER(ct.c_double)
    lib.evaluate.argtypes = [ct.c_size_t, pointer, pointer]

    def bind(x, out):
        if x.shape[1] != n or out.shape != (len(x), 4*n - 2) or not out.flags.writeable:
            raise ValueError("Invalid diode buffers")
        if any(a.dtype != np.float64 or not a.flags.c_contiguous for a in (x, out)):
            raise ValueError("Expected contiguous double buffers")
        args = (len(x), x.ctypes.data_as(pointer), out.ctypes.data_as(pointer))

        def run():
            flags = lib.evaluate(*args)
            if flags:
                raise RuntimeError(f"OSDI evaluation returned flags {flags}")
            return out

        return run

    return bind
