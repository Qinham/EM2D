"""Common 2-D space transform. The callable supplies only the raw Cartesian spectra."""

import numpy as np
from libdlf import fourier
from scipy.special import roots_legendre

from .model import _vector, source_parts


def dlf(spectrum, d, frequencies=None, chunk=16):
    secondary = d.get("secondary", False)
    m = d["model"]
    f = d["f"] if frequencies is None else frequencies
    x = d["x"] - m.source[0]
    z = np.broadcast_to(d["z"], x.shape)
    w = d["weights"]
    out = np.zeros((len(f), len(x), 6), complex)
    parity = (
        np.array([1, 1, -1, 1, 1, -1]) if m.source[5] == 0 else np.array([-1, -1, 1, -1, -1, 1])
    )
    if m.source[5] and np.any(m.source[3:5]):
        for part in source_parts(m):
            out += dlf(spectrum, {**d, "model": part}, frequencies, chunk)
        return out
    for zz in np.unique(z):
        ix = np.flatnonzero((z == zz) & (abs(x) >= 0.08))
        near = np.flatnonzero((z == zz) & (abs(x) < 0.08))
        if len(ix):
            k = w[None, :, 0] / abs(x[ix, None])
            wp = w[:, 2] + 1j * np.sign(x[ix, None]) * w[:, 1]
            for start in range(0, len(f), chunk):
                p = spectrum(m, 2 * np.pi * f[start : start + chunk], k, float(zz), secondary)
                n = p * parity
                out[start : start + chunk, ix] = (
                    np.sum(p * wp[None, :, :, None] + n * wp.conj()[None, :, :, None], axis=2)
                    * m.source[2]
                    / (2 * np.pi * abs(x[ix])[None, :, None])
                )
        if len(near):
            a, b = roots_legendre(256)
            t = (a + 1) / 2
            scale = 1 / max(abs(zz - m.source[1]), 1)
            k = scale * t / (1 - t)
            ww = b / 2 * scale / (1 - t) ** 2
            for start in range(0, len(f), chunk):
                p = spectrum(
                    m, 2 * np.pi * f[start : start + chunk], k[None, :], float(zz), secondary
                )[:, 0]
                n = p * parity
                for j in near:
                    ph = np.exp(1j * k * x[j])
                    out[start : start + chunk, j] = (
                        np.sum(
                            (p * ph[None, :, None] + n * ph.conj()[None, :, None])
                            * ww[None, :, None],
                            axis=1,
                        )
                        * m.source[2]
                        / (2 * np.pi)
                    )
    return out


def frequency_fields(
    spectrum, model, frequencies, x, z, weights=None, *, secondary=False, chunk=16
):
    f = _vector(frequencies, "frequency")
    x = _vector(x, "x")
    z = np.broadcast_to(np.asarray(z, float), x.shape)
    if (
        np.any(f <= 0)
        or not np.isfinite(z).all()
        or (not isinstance(chunk, (int, np.integer)))
        or (chunk < 1)
    ):
        raise ValueError("Expected positive frequencies and chunk size, and finite receiver depths")
    weights = fourier.key_601_2009().T if weights is None else np.asarray(weights, float)
    if (
        weights.ndim != 2
        or weights.shape[1] != 3
        or (not len(weights))
        or (not np.isfinite(weights).all())
    ):
        raise ValueError("DLF weights must contain three finite columns")
    return dlf(
        spectrum,
        {"model": model, "f": f, "x": x, "z": z, "weights": weights, "secondary": secondary},
        chunk=chunk,
    )
