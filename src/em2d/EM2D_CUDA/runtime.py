import ctypes as ct
import hashlib
import os
import tempfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np


class CudaError(RuntimeError):
    pass


class Buffer:
    def __init__(self, runtime, size):
        self.runtime, self.size = (runtime, int(size))
        self.ptr = ct.c_uint64()
        runtime.check(runtime.driver.cuMemAlloc_v2(ct.byref(self.ptr), max(1, self.size)))

    def upload(self, array):
        array = np.ascontiguousarray(array)
        if array.nbytes > self.size:
            raise ValueError("Device buffer is too small.")
        self.runtime.check(
            self.runtime.driver.cuMemcpyHtoD_v2(
                self.ptr, ct.c_void_p(array.ctypes.data), array.nbytes
            )
        )
        return self

    def download(self, shape, dtype=np.float64):
        array = np.empty(shape, dtype=dtype)
        if array.nbytes > self.size:
            raise ValueError("Device buffer is too small.")
        self.runtime.check(
            self.runtime.driver.cuMemcpyDtoH_v2(
                ct.c_void_p(array.ctypes.data), self.ptr, array.nbytes
            )
        )
        return array

    def close(self):
        if self.ptr.value:
            self.runtime.check(self.runtime.driver.cuMemFree_v2(self.ptr))
            self.ptr.value = 0

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class _PacketOwner:
    def __init__(self, buffer, references):
        self.buffer = buffer
        self.references = references


class _InputView(Buffer):
    def __init__(self, owner, offset, size):
        self.owner = owner
        self.runtime = owner.buffer.runtime
        self.size = int(size)
        self.ptr = ct.c_uint64(owner.buffer.ptr.value + int(offset))
        self.closed = False

    def close(self):
        if not self.closed:
            self.closed = True
            self.ptr.value = 0
            self.owner.references -= 1
            if self.owner.references == 0:
                self.owner.buffer.close()


class BorrowedBuffer(Buffer):
    def __init__(self, parent, offset, size):
        self.runtime = parent.runtime
        self.size = int(size)
        self.ptr = ct.c_uint64(parent.ptr.value + int(offset))

    def close(self):
        self.ptr.value = 0


class SharedRuntime:
    def __init__(self, device=0, register_limit=0):
        if os.name != "nt":
            raise CudaError(
                "This launcher currently targets Windows CUDA. The .cu kernels are portable."
            )
        self.driver = ct.WinDLL("nvcuda.dll")
        self.module_cache, self.context = ({}, ct.c_void_p())
        self.function_cache = {}
        self.register_limit = int(register_limit)
        self._bind_driver()
        self.check(self.driver.cuInit(0))
        self.device = ct.c_int()
        self.check(self.driver.cuDeviceGet(ct.byref(self.device), int(device)))
        name = ct.create_string_buffer(256)
        self.check(self.driver.cuDeviceGetName(name, len(name), self.device))
        major, minor = (ct.c_int(), ct.c_int())
        self.check(self.driver.cuDeviceGetAttribute(ct.byref(major), 75, self.device))
        self.check(self.driver.cuDeviceGetAttribute(ct.byref(minor), 76, self.device))
        self.name, self.arch = (name.value.decode(), f"compute_{major.value}{minor.value}")
        version = ct.c_int()
        self.check(self.driver.cuDriverGetVersion(ct.byref(version)))
        self.driver_version = version.value
        with ExitStack() as resources:
            self.nvrtc = self._load_nvrtc(resources)
            self._bind_nvrtc()
            self.check(self.driver.cuDevicePrimaryCtxRetain(ct.byref(self.context), self.device))
            resources.callback(self._release_context)
            self.check(self.driver.cuCtxSetCurrent(self.context))
            self._resources = resources.pop_all()
        self.closed = False

    def _release_context(self):
        self.check(self.driver.cuDevicePrimaryCtxRelease(self.device))

    def activate(self):
        if self.closed:
            raise CudaError("The CUDA runtime is closed")
        self.check(self.driver.cuCtxSetCurrent(self.context))

    def _bind_driver(self):
        p, i, u, z, d = (ct.c_void_p, ct.c_int, ct.c_uint, ct.c_size_t, ct.c_uint64)
        signatures = {
            "cuInit": [u],
            "cuDeviceGet": [ct.POINTER(i), i],
            "cuDeviceGetName": [p, i, i],
            "cuDeviceGetAttribute": [ct.POINTER(i), i, i],
            "cuDriverGetVersion": [ct.POINTER(i)],
            "cuDevicePrimaryCtxRetain": [ct.POINTER(p), i],
            "cuDevicePrimaryCtxRelease": [i],
            "cuCtxSetCurrent": [p],
            "cuCtxSynchronize": [],
            "cuMemAlloc_v2": [ct.POINTER(d), z],
            "cuMemFree_v2": [d],
            "cuMemcpyHtoD_v2": [d, p, z],
            "cuMemcpyDtoH_v2": [p, d, z],
            "cuModuleLoadData": [ct.POINTER(p), p],
            "cuModuleUnload": [p],
            "cuModuleGetFunction": [ct.POINTER(p), p, ct.c_char_p],
            "cuLaunchKernel": [p, u, u, u, u, u, u, u, p, p, p],
            "cuGetErrorString": [i, ct.POINTER(ct.c_char_p)],
        }
        for name, args in signatures.items():
            function = getattr(self.driver, name)
            function.argtypes, function.restype = (args, i)

    def check(self, status):
        if status:
            error = ct.c_char_p()
            self.driver.cuGetErrorString(status, ct.byref(error))
            raise CudaError(
                f"CUDA {status}: {(error.value.decode() if error.value else 'unknown error')}"
            )

    def _load_nvrtc(self, resources):
        roots = []
        if os.environ.get("CUDA_PATH"):
            roots.append(Path(os.environ["CUDA_PATH"]))
        base = (
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "NVIDIA GPU Computing Toolkit/CUDA"
        )
        roots.extend(sorted(base.glob("v*"), reverse=True))
        for root in roots:
            for folder in (root / "bin/x64", root / "bin"):
                candidates = list(folder.glob("nvrtc64*.dll"))
                if candidates:
                    resources.enter_context(os.add_dll_directory(str(folder)))
                    return ct.CDLL(str(candidates[0]))
        raise CudaError("NVRTC DLL not found. Install CUDA Toolkit or set CUDA_PATH.")

    def _bind_nvrtc(self):
        p, i, z = (ct.c_void_p, ct.c_int, ct.c_size_t)
        signatures = {
            "nvrtcCreateProgram": [ct.POINTER(p), ct.c_char_p, ct.c_char_p, i, p, p],
            "nvrtcCompileProgram": [p, i, ct.POINTER(ct.c_char_p)],
            "nvrtcGetProgramLogSize": [p, ct.POINTER(z)],
            "nvrtcGetProgramLog": [p, p],
            "nvrtcGetPTXSize": [p, ct.POINTER(z)],
            "nvrtcGetPTX": [p, p],
            "nvrtcDestroyProgram": [ct.POINTER(p)],
            "nvrtcVersion": [ct.POINTER(i), ct.POINTER(i)],
        }
        for name, args in signatures.items():
            function = getattr(self.nvrtc, name)
            function.argtypes, function.restype = (args, i)

    def function(self, module, name):
        key = (module.value, name)
        if key in self.function_cache:
            return self.function_cache[key]
        result = ct.c_void_p()
        self.check(self.driver.cuModuleGetFunction(ct.byref(result), module, name.encode()))
        self.function_cache[key] = result
        return result

    def synchronize(self):
        self.check(self.driver.cuCtxSynchronize())

    def close(self):
        if self.closed:
            return
        try:
            self.activate()
            self.synchronize()
            for module in self.module_cache.values():
                self.check(self.driver.cuModuleUnload(module))
        finally:
            self.module_cache.clear()
            self.function_cache.clear()
            self.closed = True
            self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def arena(self, arrays, sizes):
        arrays = [np.ascontiguousarray(a) for a in arrays]
        offsets = []
        total = 0
        for a in arrays:
            total = (total + 15) // 16 * 16
            offsets.append(total)
            total += a.nbytes
        packet = np.zeros(total, dtype=np.uint8)
        for a, off in zip(arrays, offsets):
            packet[off : off + a.nbytes] = a.view(np.uint8).reshape(-1)
        work = []
        for size in sizes:
            total = (total + 255) // 256 * 256
            work.append(total)
            total += max(1, int(size))
        buffer = Buffer(self, total)
        try:
            buffer.upload(packet)
        except BaseException:
            buffer.close()
            raise
        owner = _PacketOwner(buffer, len(arrays) + len(sizes))
        inputs = [_InputView(owner, off, a.nbytes) for a, off in zip(arrays, offsets)]
        outputs = [_InputView(owner, off, int(size)) for off, size in zip(work, sizes)]
        return (inputs, outputs)

    def launch(self, function, grid, block, args, shared=0):
        converted = []
        for value in args:
            if isinstance(value, Buffer):
                converted.append(value.ptr)
            elif isinstance(value, int):
                converted.append(ct.c_int(value))
            elif isinstance(value, float):
                converted.append(ct.c_double(value))
            else:
                raise TypeError(type(value))
        pointers = (ct.c_void_p * len(args))(*(ct.addressof(v) for v in converted))
        self.check(self.driver.cuCtxSetCurrent(self.context))
        self.check(
            self.driver.cuLaunchKernel(
                function, int(grid), 1, 1, int(block), 1, 1, shared, None, pointers, None
            )
        )

    def compile(self, source_file, layers, defines=()):
        if not 1 <= layers <= 64:
            raise ValueError("The CUDA solver supports 1 to 64 layers")
        key = (source_file, layers, tuple(defines))
        if key in self.module_cache:
            return self.module_cache[key]
        source = source_file.read_bytes()
        options = [
            f"--gpu-architecture={self.arch}",
            "--std=c++14",
            "--fmad=false",
            "--ftz=false",
            "--prec-div=true",
            "--prec-sqrt=true",
            f"-DMAX_LAYERS={layers}",
        ]
        options.extend((f"-D{name}={int(value)}" for name, value in defines))
        if self.register_limit:
            options.append(f"--maxrregcount={self.register_limit}")
        nv_major, nv_minor = (ct.c_int(), ct.c_int())
        self.nvrtc.nvrtcVersion(ct.byref(nv_major), ct.byref(nv_minor))
        digest = hashlib.sha256(
            source + repr((options, nv_major.value, nv_minor.value)).encode()
        ).hexdigest()
        cache = Path(
            os.environ.get("EM2D_CUDA_CACHE", Path(tempfile.gettempdir()) / "em2d" / "cuda")
        )
        cache.mkdir(parents=True, exist_ok=True)
        ptx_file = cache / (digest + ".ptx")
        if ptx_file.is_file():
            ptx = ptx_file.read_bytes()
        else:
            ptx = self._compile_ptx(source, source_file.name, options)
            with tempfile.NamedTemporaryFile(dir=cache, delete=False) as temp:
                tmp_path = Path(temp.name)
                temp.write(ptx)
            try:
                if not ptx_file.exists():
                    try:
                        tmp_path.replace(ptx_file)
                    except PermissionError:
                        if not ptx_file.exists():
                            raise
            finally:
                tmp_path.unlink(missing_ok=True)
        module = ct.c_void_p()
        self.check(self.driver.cuModuleLoadData(ct.byref(module), ct.create_string_buffer(ptx)))
        self.module_cache[key] = module
        return module

    def _compile_ptx(self, source, name, options):
        program = ct.c_void_p()
        status = self.nvrtc.nvrtcCreateProgram(
            ct.byref(program), source, name.encode(), 0, None, None
        )
        if status:
            raise CudaError(f"nvrtcCreateProgram failed with status {status}")
        try:
            opts = (ct.c_char_p * len(options))(*(x.encode() for x in options))
            status = self.nvrtc.nvrtcCompileProgram(program, len(options), opts)
            size = ct.c_size_t()
            if status:
                self.nvrtc.nvrtcGetProgramLogSize(program, ct.byref(size))
                log = ct.create_string_buffer(max(1, size.value))
                self.nvrtc.nvrtcGetProgramLog(program, log)
                raise CudaError(log.value.decode(errors="replace"))
            status = self.nvrtc.nvrtcGetPTXSize(program, ct.byref(size))
            if status:
                raise CudaError(f"nvrtcGetPTXSize failed with status {status}")
            data = ct.create_string_buffer(size.value)
            status = self.nvrtc.nvrtcGetPTX(program, data)
            if status:
                raise CudaError(f"nvrtcGetPTX failed with status {status}")
            return data.raw
        finally:
            self.nvrtc.nvrtcDestroyProgram(ct.byref(program))
