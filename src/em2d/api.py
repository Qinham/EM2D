from contextlib import contextmanager
from functools import partial

from . import dlf
from .radar import _prepare_cartesian, _ptam_fields, _uniform_fields
from .transforms import _step_fields

BACKENDS = ("2D-empymod", "EM2D_CPU", "EM2D_CUDA")
_ALIASES = {"empymod": "2D-empymod", "cpu": "EM2D_CPU", "cuda": "EM2D_CUDA"}


def backend_name(backend):
    if isinstance(backend, str):
        name = _ALIASES.get(backend, backend)
        if name in BACKENDS:
            return name
    raise ValueError(f"Set backend to one of {', '.join(BACKENDS)} (received {backend!r})")


class _Solver:
    def __init__(self, name, spectrum, frequency_fields):
        self.name = name
        self.frequency_fields = frequency_fields
        self.step_fields = partial(_step_fields, frequency_fields)
        prepare = partial(_prepare_cartesian, spectrum)
        self.uniform_fields = partial(_uniform_fields, prepare, dense=True)
        self.ptam_fields = partial(_ptam_fields, prepare, full_capacity=True)


@contextmanager
def _open_solver(backend):
    name = backend_name(backend)
    if name == "EM2D_CUDA":
        from . import cuda
        from .cuda.fields import _unit_spectrum

        try:
            runtime = cuda.SharedRuntime()
        except (OSError, cuda.CudaError) as exc:
            raise cuda.CudaError(f"EM2D_CUDA is unavailable: {exc}") from exc
        with runtime:
            yield _Solver(
                name,
                partial(_unit_spectrum, runtime=runtime),
                partial(cuda.frequency_fields, runtime=runtime),
            )
        return

    if name == "EM2D_CPU":
        from .cpu.cartesian import spectrum
    else:
        try:
            from .empymod.spectrum import spectrum
        except ModuleNotFoundError as exc:
            if exc.name == "empymod":
                raise ModuleNotFoundError(
                    '2D-empymod requires the reference extra. Run python -m pip install ".[reference]".'
                ) from exc
            raise
    yield _Solver(name, spectrum, partial(dlf.frequency_fields, spectrum))


def frequency_fields(model, frequencies, x, z, weights=None, *, backend, secondary=False, chunk=16):
    with _open_solver(backend) as solver:
        return solver.frequency_fields(
            model, frequencies, x, z, weights, secondary=secondary, chunk=chunk
        )


def step_fields(
    model,
    times,
    x,
    z,
    weights=None,
    *,
    backend,
    time_filter=None,
    derivative=False,
    bandwidth=None,
    convert_b=True,
    mu0=1.2566370614359173e-6,
):
    with _open_solver(backend) as solver:
        return solver.step_fields(
            model,
            times,
            x,
            z,
            weights,
            time_filter=time_filter,
            derivative=derivative,
            bandwidth=bandwidth,
            convert_b=convert_b,
            mu0=mu0,
        )


def uniform_fields(model, frequencies, x, z, k, weights, *, backend, secondary=False):
    with _open_solver(backend) as solver:
        return solver.uniform_fields(model, frequencies, x, z, k, weights, secondary=secondary)


def ptam_fields(
    model, frequencies, x, z, dk, initial_counts, capacity, *, backend, secondary=False
):
    with _open_solver(backend) as solver:
        return solver.ptam_fields(
            model, frequencies, x, z, dk, initial_counts, capacity, secondary=secondary
        )
