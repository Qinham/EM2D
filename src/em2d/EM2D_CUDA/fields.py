from os import PathLike

import numpy as np

from ..model import _vector
from .radar import fixed_value
from .space import csem_value
from .support import geometry, launch_grt, mode_of, read_filter, runtime_context, source_geometry


def spectral_fields(model, frequencies, wavenumbers, receiver_z, *, secondary=False, runtime=None):
    f = np.ascontiguousarray(frequencies, dtype=np.float64).reshape(-1)
    fields = _unit_spectrum(
        model, 2 * np.pi * f, wavenumbers, receiver_z, secondary, runtime=runtime
    )
    return fields * float(model.source[2])


def _unit_spectrum(model, omega, wavenumbers, receiver_z, secondary=False, *, runtime=None):
    omega = _vector(omega, "angular frequency")
    k = np.ascontiguousarray(wavenumbers, dtype=np.float64)
    if k.ndim == 1:
        k = k[None, :]
    if k.ndim not in (2, 3) or (k.ndim == 3 and len(k) != len(omega)):
        raise ValueError("k must have shape (nk,), (ns,nk), or (nf,ns,nk).")
    if (
        not k.size
        or not np.isfinite(receiver_z)
        or np.any(omega <= 0)
        or (not np.isfinite(k).all())
    ):
        raise ValueError("Use finite k and finite positive frequencies.")
    nf = len(omega)
    ns, nk = k.shape[-2:]
    count = nf * ns * nk
    mode = mode_of(model)
    if not mode:
        return np.zeros((nf, ns, nk, 6), np.complex128)
    m = model
    z = float(receiver_z)
    r, rg = geometry(m, np.array([z]))
    src, sg = source_geometry(m)
    arrays = [m.material, src, np.diff(m.edges), sg, k, omega]
    with runtime_context(runtime) as rt:
        inputs, work = rt.arena(arrays, [nf * m.layers * 11 * 16, count * 6 * 16])
        try:
            mat, source, thick, sourcegeom, nodes, w = inputs
            coef, out = work
            launch_grt(
                rt,
                m,
                z,
                mode,
                (nf, ns, nk),
                int(k.ndim == 3),
                (r, rg),
                (mat, coef, source, thick, sourcegeom, nodes, w),
                secondary,
                out,
            )
            return out.download((nf, ns, nk, 6), np.complex128)
        finally:
            for b in inputs + work:
                b.close()


def _check_backend(backend):
    if backend not in ("v7", "v6"):
        raise ValueError(f"Unknown spectral backend {backend!r}")


def frequency_fields(
    model,
    frequencies,
    x,
    z,
    filter_name="fourier_key_601_2009_sincos",
    *,
    backend="v7",
    runtime=None,
    secondary=False,
    chunk=1024,
):
    _check_backend(backend)
    f = _vector(frequencies, "frequency")
    x = _vector(x, "x")
    z = np.broadcast_to(np.asarray(z, float), x.shape)
    if np.any(f <= 0) or not np.isfinite(z).all():
        raise ValueError("Expected positive frequencies and finite receiver depths")
    if not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError("Expected a positive frequency chunk size")
    if filter_name is None:
        filter_name = "fourier_key_601_2009_sincos"
    if isinstance(filter_name, (str, PathLike)):
        weights = read_filter(filter_name)
    else:
        weights = np.ascontiguousarray(filter_name, dtype=np.float64)
    if (
        weights.ndim != 2
        or weights.shape[1] != 3
        or (not len(weights))
        or (not np.isfinite(weights).all())
    ):
        raise ValueError("DLF weights must contain three finite columns")
    with runtime_context(runtime) as rt:
        return csem_value(model, f, x, z, weights, rt, secondary, min(chunk, 1024))


def frequency_quadrature(config, *, backend="v7", runtime=None):
    _check_backend(backend)
    d = dict(config)
    d["x"] = _vector(d["x"], "x")
    d["f"] = _vector(d["f"], "frequency")
    if not d["models"] or np.any(d["f"] <= 0) or (not np.isfinite(d["z"])):
        raise ValueError("Expected models, positive frequencies and a finite receiver depth")
    if not isinstance(d["integration_order"], (int, np.integer)) or d["integration_order"] <= 0:
        raise ValueError("Expected a positive integration order")
    if d["ns"] is not None:
        ns = d["ns"]
        observe = d["observe"] or ns
        f = d["f"]
        if (
            len(f) < 2
            or not isinstance(ns, (int, np.integer))
            or (not isinstance(observe, (int, np.integer)))
            or (not 0 < observe <= ns)
        ):
            raise ValueError("Expected at least two frequencies and 1 to ns time samples")
        df = f[1] - f[0]
        if (
            df <= 0
            or not np.allclose(f, (np.arange(len(f)) + np.rint(f[0] / df)) * df, rtol=1e-12, atol=0)
            or round(f[0] / df) + len(f) > ns // 2 + 1
        ):
            raise ValueError("The frequencies must be consecutive positive FFT bins")
    with runtime_context(runtime) as rt:
        return fixed_value(d, rt)


def step_fields(
    model, x, z, times, *, derivative=False, backend="v7", time_filter="key81", runtime=None
):
    from scipy.constants import mu_0

    times = _vector(times, "time")
    x = _vector(x, "x")
    if np.any(times <= 0):
        raise ValueError("Step-off times must be positive")
    if time_filter != "key81":
        raise ValueError("The CUDA step-off time filter must be 'key81'")
    base, _, cosine = read_filter("fourier_key_81_2009_sincos").T
    omega = (base[None, :] / times[:, None]).ravel()
    F = frequency_fields(model, omega / (2 * np.pi), x, z, backend=backend, runtime=runtime)
    if model.kind == 1:
        F *= (-1j * omega * mu_0)[:, None, None]
    if derivative:
        F *= (-1j * omega)[:, None, None]
    F[..., 3:] *= mu_0
    return np.einsum(
        "w,twrc->trc",
        2 / np.pi * cosine / base,
        F.imag.reshape(len(times), len(base), len(x), 6),
    )
