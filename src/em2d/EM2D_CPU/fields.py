from functools import lru_cache

import numpy as np
from libdlf import fourier
from scipy.integrate import quad_vec
from scipy.special import roots_legendre

from ..model import _geometry, _modes, _omega, _vector
from ..transforms import _step_fields
from .modal import evaluate


def _spectrum(model, omega, k, geom, mode, secondary):
    tm, vertical, direction, _ = mode
    empty = np.empty((0, 0), complex)
    return evaluate(
        omega,
        k.reshape(1, -1),
        empty,
        empty,
        *geom,
        tm,
        bool(model.kind),
        vertical,
        direction,
        secondary,
        False,
    )[:, 0]


def spectral_fields(model, frequencies, k, z, *, secondary=False, source_plane="average"):
    omega = _omega(frequencies)
    k = _vector(k, "wavenumbers")
    geom = _geometry(model, float(z), source_plane)
    fields = np.zeros((len(omega), len(k), 6), complex)
    for mode in _modes(model):
        fields[..., list(mode[3])] += _spectrum(model, omega, k, geom, mode, secondary)
    return fields


@lru_cache(maxsize=4)
def _legendre(n):
    a, b = roots_legendre(n)
    t = (a + 1) / 2
    return (t / (1 - t), b / 2 / (1 - t) ** 2)


def _dlf_nodes(radius, weights, near, separation, order):
    if near:
        a, b = _legendre(order)
        scale = 1 / max(abs(separation), 1)
        k = np.broadcast_to(a * scale, (len(radius), len(a)))
        phase = k * radius[:, None]
        even = b * scale / np.pi * np.cos(phase)
        odd = 1j * b * scale / np.pi * np.sin(phase)
    else:
        k = weights[None, :, 0] / radius[:, None]
        even = weights[None, :, 2] / (np.pi * radius[:, None])
        odd = 1j * weights[None, :, 1] / (np.pi * radius[:, None])
    return (
        np.ascontiguousarray(k),
        np.ascontiguousarray(even, dtype=complex),
        np.ascontiguousarray(odd),
    )


def frequency_fields(
    model,
    frequencies,
    x,
    z,
    weights=None,
    *,
    secondary=False,
    near_offset=0.08,
    legendre_order=256,
    near_rule="legendre",
    source_plane="average",
    rtol=1e-06,
    atol=1e-12,
):
    omega = _omega(frequencies)
    x = _vector(x, "x") - model.source[0]
    z = np.broadcast_to(np.asarray(z, float), x.shape)
    if not np.isfinite(z).all():
        raise ValueError("Receiver depths must be finite")
    if weights is None:
        weights = fourier.key_601_2009().T
    weights = np.asarray(weights, dtype=float)
    if (
        weights.ndim != 2
        or weights.shape[1] != 3
        or (not len(weights))
        or (not np.isfinite(weights).all())
    ):
        raise ValueError("DLF weights must contain three finite columns")
    if not np.isfinite(near_offset) or near_offset <= 0 or legendre_order < 1:
        raise ValueError("Near-offset threshold and quadrature order must be positive")
    if near_rule not in ("legendre", "adaptive"):
        raise ValueError("Use the fixed Legendre rule or adaptive quadrature")
    fields = np.zeros((len(omega), len(x), 6), complex)
    for depth in np.unique(z):
        geom = _geometry(model, depth, source_plane)
        for near in (False, True):
            indices = np.flatnonzero((z == depth) & ((abs(x) < near_offset) == near))
            if not len(indices):
                continue
            if near and near_rule == "adaptive":
                for i in indices:

                    def integrand(k, depth=depth, offset=x[i]):
                        freq = spectral_fields(
                            model,
                            omega / (2 * np.pi),
                            [k, -k],
                            depth,
                            secondary=secondary,
                            source_plane=source_plane,
                        )
                        phase = np.exp(1j * k * offset)
                        return freq[:, 0] * phase + freq[:, 1] * phase.conjugate()

                    v, _, info = quad_vec(
                        integrand, 0.0, np.inf, epsabs=atol, epsrel=rtol, full_output=True
                    )
                    if not info.success:
                        raise ArithmeticError(f"Near-offset quadrature failed: {info.message}")
                    fields[:, i] = v * (model.source[2] / (2 * np.pi))
                continue
            radius, back = np.unique(abs(x[indices]), return_inverse=True)
            k, even, odd = _dlf_nodes(
                radius, weights, near, depth - model.source[1], legendre_order
            )
            for tm, vertical, direction, components in _modes(model):
                v = evaluate(
                    omega,
                    k,
                    even,
                    odd,
                    *geom,
                    tm,
                    bool(model.kind),
                    vertical,
                    direction,
                    secondary,
                    True,
                )[:, :, 0]
                for col, component in enumerate(components):
                    sign = np.sign(x[indices]) if (col == 1) != vertical else 1.0
                    fields[:, indices, component] += v[:, back, col] * sign * model.source[2]
    return fields


def step_fields(
    model,
    times,
    x,
    z,
    weights=None,
    *,
    time_filter=None,
    derivative=False,
    bandwidth=None,
    convert_b=True,
    mu0=1.2566370614359173e-06,
):
    return _step_fields(
        frequency_fields,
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
