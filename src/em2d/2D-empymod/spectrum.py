import empymod
import numpy as np

from ..model import _omega, _vector


def spectrum(model, omega, k, z, secondary=False):
    omega = _vector(omega, "angular frequency")
    k = np.atleast_2d(np.asarray(k, dtype=float))
    if (
        np.any(omega <= 0)
        or k.ndim != 2
        or (not k.size)
        or (not np.isfinite(k).all())
        or (not np.isfinite(z))
    ):
        raise ValueError(
            "Expected positive angular frequencies, a finite wavenumber grid and depth"
        )
    m = model.material
    L = model.layers
    etaH = np.ascontiguousarray(m[2][None, :] + 1j * omega[:, None] * m[0])
    etaV = np.ascontiguousarray(m[3][None, :] + 1j * omega[:, None] * m[1])
    zetaH = np.ascontiguousarray(1j * omega[:, None] * m[4])
    zetaV = np.ascontiguousarray(1j * omega[:, None] * m[5])
    magnetic = model.kind == 1
    if magnetic:
        etaH, zetaH = (zetaH, etaH)
        etaV, zetaV = (zetaV, etaV)
    s = model.source_layer
    r = int(np.searchsorted(model.interfaces, z, side="right"))
    depth = model.edges[:-1].copy()
    if (s == 0 or r == 0) and L > 1:
        depth[0] = min(float(model.source[1]), float(z), float(model.interfaces[0])) - max(
            1.0, abs(float(model.source[1]) - float(z))
        )
    args = (
        float(model.source[1]),
        float(z),
        s,
        r,
        depth,
        etaH,
        etaV,
        zetaH,
        zetaV,
        np.ascontiguousarray(abs(k)),
    )

    def green(ab, mrec=False):
        a, b = empymod.kernel.greenfct(*args, ab, secondary, False, mrec)
        return (a.conj(), b.conj())

    n = model.source[3:]
    wave = k[None, :, :]
    out = np.zeros((len(omega), *k.shape, 6), complex)
    if n[0] != 0:
        g11, _ = green(11)
        g31, _ = green(31)
        out[..., 0] += n[0] * g11 / 2
        out[..., 2] += -1j * n[0] * wave * g31 / 2
        out[..., 4] += -n[0] * etaV[:, r, None, None].conj() * g31 / 2
    if n[1] != 0:
        _, g22 = green(22)
        _, g24 = green(24, True)
        ey = -g22 / 2
        out[..., 1] += n[1] * ey
        out[..., 3] += -n[1] * g24 / 2
        out[..., 5] += -1j * n[1] * wave * ey / zetaV[:, r, None, None].conj()
    if n[2] != 0:
        g13, _ = green(13)
        g33, _ = green(33)
        out[..., 0] += -1j * n[2] * wave * g13 / 2
        out[..., 2] += n[2] * wave**2 * g33 / 2
        out[..., 4] += -1j * n[2] * wave * etaV[:, r, None, None].conj() * g33 / 2
    if magnetic:
        e, h = (out[..., :3].copy(), out[..., 3:].copy())
        out[..., :3] = -h
        out[..., 3:] = e
    return out


def spectral_fields(model, frequencies, k, z, *, secondary=False):
    k = np.asarray(k, dtype=float)
    out = spectrum(model, _omega(frequencies), k, z, secondary)
    return out.reshape((len(out),) + np.atleast_1d(k).shape + (6,))
