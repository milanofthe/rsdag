"""Time scalar Rust and C calls on a rotating set of input vectors."""
import ctypes as ct
from contextlib import chdir
from pathlib import Path
import subprocess
import sys
import tempfile

from compare import ca, casadi_program, measure, measurement_writer, np, reference, rsdag_program
from models import MODELS, N, PAIRS, ROTATION

DRIVER = Path(__file__).with_suffix(".c").resolve()
CASADI = Path(ca.__file__).parent.resolve()


def casadi_driver(model, output_size):
    fun = casadi_program(model, False)
    if fun.nnz_in(0) != N or fun.nnz_out(0) != output_size:
        raise ValueError("CasADi buffer sizes differ from the reference")
    fun.save("joint.casadi")
    fun.generate("joint.c", {"with_header": True})
    subprocess.run(["cc", "-O3", "-fPIC", "-shared", "-I.", f"-I{CASADI}/include",
                    DRIVER, "joint.c", f"-L{CASADI}", f"-Wl,-rpath,{CASADI}",
                    "-lcasadi", "-lm", "-o", "driver.so"], check=True)
    lib = ct.CDLL(str(Path("driver.so").resolve()))
    lib.time_calls.restype = ct.c_uint64
    lib.time_calls.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p] + [ct.c_int] * 4
    if lib.casadi_c_push_file(b"joint.casadi") or lib.casadi_c_activate(0):
        raise RuntimeError("Could not load the SX function")
    return lib


def direct_timer(program, x, out):
    if isinstance(program, tuple):
        lib, sx = program

        def time_calls(count):
            dt = lib.time_calls(sx, x.ctypes.data, out.ctypes.data, N, out.shape[1], len(x), count)
            if not dt:
                raise RuntimeError("CasADi evaluation failed")
            return dt, out
    else:
        def time_calls(count):
            dt, values = program._time_scalar(x.ravel(), count)
            return dt, np.asarray(values).reshape(out.shape)

    return time_calls


def main(seed):
    rng = np.random.default_rng(seed)
    writer = measurement_writer()
    for name, (model, *bounds) in MODELS.items():
        with tempfile.TemporaryDirectory() as tmp, chdir(tmp):
            pattern, expected = reference(model, rng.uniform(*bounds, (1, N)))
            lib = casadi_driver(model, expected.shape[1])
            try:
                programs = [rsdag_program(model, False), (lib, True),
                            rsdag_program(model, True), (lib, False)]
                methods = list(zip(PAIRS, programs, strict=True))
                measure(name, ROTATION, methods, model, pattern, bounds, rng, writer, direct_timer)
            finally:
                lib.casadi_c_pop()


if __name__ == "__main__":
    main(int(sys.argv[1]))
