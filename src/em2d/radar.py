import numpy as np
from numba import njit
from scipy.signal import ZoomFFT

from .model import Model, _modes, _omega, _vector


def _prepare_cartesian(spectrum, model, depth):
    """Separate the source terms by their Fourier parity for either spectral kernel."""
    parts = {}
    for mode in _modes(model):
        tm, vertical, direction, _ = mode
        axis = 2 if vertical else 0 if tm != bool(model.kind) else 1
        source = model.source.copy()
        source[3:] = 0.0
        source[3 + axis] = direction
        parts[mode] = Model(model.interfaces, model.material, source, model.source_type)

    def evaluate(omega, k, mode, secondary):
        fields = spectrum(parts[mode], omega, k[None, :], depth, secondary)[:, 0]
        return fields[..., list(mode[3])]

    return evaluate


def _lattice_projection(k, radius):
    if len(radius) < 32 or len(k) < 512 or radius[0] != 0:
        return None
    dk, dx = (k[1], radius[1])
    if dk <= 0 or not np.array_equal(k, dk * np.arange(len(k))):
        return None
    if not np.array_equal(radius, dx * np.arange(len(radius))):
        return None
    last = len(radius) - 1
    transform = ZoomFFT(
        len(k), [-last * dk * dx, last * dk * dx], 2 * last + 1, fs=2 * np.pi, endpoint=True
    )

    def project(spectra, odd):
        z = transform(np.ascontiguousarray(spectra), axis=-1)
        plus, minus = (z[:, last::-1], z[:, last:])
        return (plus - minus if odd else plus + minus) * 0.5

    return project


def _direct_projection(k, radii, weights=None):
    cached = None
    limit = 1 << (24 if weights is not None else 22)

    def basis_for(r, odd):
        arg = k[:, None] * r
        basis = np.sin(arg) if odd else np.cos(arg)
        if weights is not None:
            basis *= weights[:, None]
        return basis

    if len(k) * len(radii) <= limit:
        arg = k[:, None] * radii
        cached = (np.cos(arg), np.sin(arg))
        if weights is not None:
            for basis in cached:
                basis *= weights[:, None]
    width = max(1, (1 << 20) // len(k))

    def project(spectra, odd):
        a = np.ascontiguousarray(spectra.real)
        b = np.ascontiguousarray(spectra.imag)
        if cached is not None:
            basis = cached[int(odd)]
            out = a @ basis + 1j * (b @ basis)
        else:
            out = np.empty((len(spectra), len(radii)), complex)
            for lo in range(0, len(radii), width):
                sl = slice(lo, lo + width)
                basis = basis_for(radii[sl], odd)
                out[:, sl] = a @ basis + 1j * (b @ basis)
        return 1j * out if odd else out

    return project


@njit(cache=True)
def _average(peaks, first_peak):
    values = np.empty(10)
    first = 0 if first_peak else 1
    for j in range(5):
        values[2 * j] = peaks[first, j]
        values[2 * j + 1] = peaks[1 - first, j]
    for n in range(9, 0, -1):
        for j in range(n):
            values[j] = (values[j] + values[j + 1]) / 2
    return values[0]


@njit(cache=True)
def _ptam_part(terms, count, dk):
    total = 0.0
    for j in range(count):
        total += terms[j]
    a = total + terms[count]
    b = a + terms[count + 1]
    peaks = np.empty((2, 5))
    first_position = np.empty(2)
    counts = np.zeros(2, np.int64)
    for j in range(count + 2, len(terms)):
        c = b + terms[j]
        if a == b and b == c:
            return (b, j + 1)
        if ((b > a or b < a) and b == c) and terms[j] == 0:
            return (b, j + 1)
        kind = -1
        if b >= a and b > c or (b > a and b == c):
            kind = 0
        elif b <= a and b < c or (b < a and b == c):
            kind = 1
        if kind >= 0 and counts[kind] < 5:
            q1, q2 = (2 * c - 4 * b + 2 * a, 4 * b - c - 3 * a)
            pos, height = (j * dk - dk, b)
            if q1 != 0:
                pos, height = (j * dk - 2 * dk - q2 * dk / q1, a - q2 * q2 / (4 * q1))
            if counts[kind] == 0:
                first_position[kind] = pos
            peaks[kind, counts[kind]] = height
            counts[kind] += 1
            if counts[0] == 5 and counts[1] == 5:
                return (_average(peaks, first_position[0] < first_position[1]), j + 1)
        a, b = (b, c)
    return (0.0, -1)


@njit(cache=True, nogil=True)
def _ptam(terms, counts, dk):
    fields = np.empty((len(counts), terms.shape[2]), np.complex128)
    used = np.empty(fields.shape, np.int32)
    for fi in range(len(counts)):
        for ci in range(terms.shape[2]):
            v = terms[fi, :, ci]
            re, nr = _ptam_part(v.real, counts[fi], dk)
            im, ni = _ptam_part(v.imag, counts[fi], dk)
            fields[fi, ci] = complex(re, im)
            used[fi, ci] = -1 if min(nr, ni) < 0 else max(nr, ni)
    return (fields, used)


def _uniform_fields(
    prepare_spectrum, model, frequencies, x, z, k, weights, *, secondary=False, dense=False
):
    omega = _omega(frequencies)
    k, w = (_vector(k, "wavenumbers"), _vector(weights, "weights"))
    if k.shape != w.shape or np.any(k < 0):
        raise ValueError("Expected one weight for each nonnegative wavenumber")
    x = _vector(x, "x") - model.source[0]
    z = np.broadcast_to(np.asarray(z, float), x.shape)
    if not np.isfinite(z).all():
        raise ValueError("Receiver depths must be finite")
    out = np.zeros((len(omega), len(x), 6), complex)
    block = max(1, min(16, (1 << 20) // len(k))) if dense else max(1, min(32, (1 << 19) // len(k)))
    modes = list(_modes(model))
    for depth in np.unique(z):
        indices = np.flatnonzero(z == depth)
        radii, back = np.unique(abs(x[indices]), return_inverse=True)
        evaluate = prepare_spectrum(model, depth)
        project = None if dense else _lattice_projection(k, radii)
        project = project or _direct_projection(k, radii, w / np.pi if dense else None)
        for start in range(0, len(omega), block):
            sl = slice(start, start + block)
            for mode in modes:
                v = evaluate(omega[sl], k, mode, secondary)
                if not dense:
                    v *= (w * (model.source[2] / np.pi))[None, :, None]
                for j, comp in enumerate(mode[3]):
                    odd = (j == 1) != mode[1]
                    projected = project(v[:, :, j], odd)
                    if dense:
                        projected *= model.source[2]
                    signs = np.sign(x[indices]) if odd else 1.0
                    out[sl, indices, comp] += projected[:, back] * signs
    return out


def _ptam_fields(
    prepare_spectrum,
    model,
    frequencies,
    x,
    z,
    dk,
    initial_counts,
    capacity,
    *,
    secondary=False,
    full_capacity=False,
):
    omega = _omega(frequencies)
    counts = np.asarray(initial_counts)
    if (
        not np.isfinite(dk)
        or dk <= 0
        or counts.shape != omega.shape
        or (counts.dtype.kind not in "iu")
        or np.any(counts < 1)
        or (capacity < counts.max() + 3)
    ):
        raise ValueError("Invalid PTAM spacing, counts or capacity")
    x = _vector(x, "x") - model.source[0]
    z = np.broadcast_to(np.asarray(z, float), x.shape)
    if not np.isfinite(z).all():
        raise ValueError("Receiver depths must be finite")
    result = np.zeros((len(omega), len(x), 6), complex)
    used = np.zeros(result.shape, np.int32)
    modes = list(_modes(model))
    active = sorted({c for mode in modes for c in mode[3]})
    scale = model.source[2] * dk / (2 * np.pi)
    if not active:
        return (result, used)
    batch_size = max(1, min(16, (1 << 19) // int(capacity)))
    for depth in np.unique(z):
        indices = np.flatnonzero(z == depth)
        evaluate = prepare_spectrum(model, depth)
        for start in range(0, len(omega), batch_size):
            sl = slice(start, start + batch_size)
            block = omega[sl]
            cap = (
                int(capacity) if full_capacity else min(int(capacity), int(counts[sl].max()) + 1024)
            )
            first = 0
            parts = []
            for attempt in range(6):
                k = np.arange(first, cap, dtype=float) * dk
                parts.append([evaluate(block, k, mode, secondary) * scale for mode in modes])
                all_k = np.arange(cap, dtype=float) * dk
                complete = True
                for ri in indices:
                    phase = np.exp(1j * all_k * x[ri])
                    even, odd = (2 * phase.real, 2j * phase.imag)
                    even[0], odd[0] = (1.0, 1.0)
                    terms = np.zeros((len(block), cap, len(active)), complex)
                    for mi, mode in enumerate(modes):
                        pos = 0
                        for batch in parts:
                            v = batch[mi]
                            section = slice(pos, pos + v.shape[1])
                            for j, c in enumerate(mode[3]):
                                weight = odd if (j == 1) != mode[1] else even
                                terms[:, section, active.index(c)] += v[:, :, j] * weight[section]
                            pos += v.shape[1]
                    values, nused = _ptam(terms, counts[sl], dk)
                    result[sl, ri, :][:, active] = values
                    used[sl, ri, :][:, active] = nused
                    complete &= np.all(nused >= 0)
                if complete:
                    break
                first, cap = (cap, max(int(capacity), 2 * cap))
            else:
                raise ArithmeticError(
                    "PTAM did not converge before capacity expansions were exhausted"
                )
    return (result, used)
