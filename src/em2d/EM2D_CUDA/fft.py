import ctypes as ct
from pathlib import Path


class CufftPlan:
    def __init__(self, runtime, ns, batch):
        folder = Path(runtime.nvrtc._name).parent
        library = next(iter(sorted(folder.glob("cufft64_*.dll"), reverse=True)), None)
        if library is None:
            raise RuntimeError(f"cuFFT was not found in {folder}")
        self.library = ct.CDLL(str(library))
        self.library.cufftPlan1d.argtypes = [ct.POINTER(ct.c_int), ct.c_int, ct.c_int, ct.c_int]
        self.library.cufftExecZ2D.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p]
        self.library.cufftDestroy.argtypes = [ct.c_int]
        self.handle = ct.c_int()
        self.check(self.library.cufftPlan1d(ct.byref(self.handle), int(ns), 108, int(batch)))

    def check(self, status):
        if status:
            raise RuntimeError(f"cuFFT error {status}")

    def run(self, spectrum, output):
        self.check(
            self.library.cufftExecZ2D(
                self.handle, ct.c_void_p(spectrum.ptr.value), ct.c_void_p(output.ptr.value)
            )
        )

    def close(self):
        if self.handle.value:
            self.check(self.library.cufftDestroy(self.handle))
            self.handle.value = 0
