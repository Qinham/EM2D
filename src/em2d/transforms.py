from fractions import Fraction

import numpy as np
from libdlf import fourier

from .model import _vector


def _step_fields(
    frequency_fields,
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
    t = _vector(times, "time")
    if np.any(t <= 0):
        raise ValueError("Step-off times must be positive")
    base, _, cosine = fourier.key_81_2009() if time_filter is None else np.asarray(time_filter)
    x = _vector(x, "x")
    out = np.empty((len(t), len(x), 6))
    for start in range(0, len(t), 48):
        sl = slice(start, start + 48)
        omega = (base[None, :] / t[sl, None]).ravel()
        field = frequency_fields(model, omega / (2 * np.pi), x, z, weights)
        factor = np.ones(len(omega), complex)
        if model.kind:
            factor *= -1j * omega * mu0
        if derivative:
            factor *= -1j * omega
        if bandwidth is not None:
            if bandwidth <= 0:
                raise ValueError("Bandwidth must be positive")
            factor /= 1 - 1j * omega / (2 * np.pi * bandwidth)
        field *= factor[:, None, None]
        if convert_b:
            field[..., 3:] *= mu0
        out[sl] = np.einsum(
            "w,twrc->trc", 2 / np.pi * cosine / base, field.imag.reshape(-1, len(base), len(x), 6)
        )
    return out


def band_waveform(frequencies, fields, times, wavelet=None):
    f = _vector(frequencies, "frequency")
    t = _vector(times, "time")
    if len(f) < 2:
        raise ValueError("At least two equally spaced frequencies are required")
    df = f[1] - f[0]
    if df <= 0 or not np.array_equal(f, f[0] + df * np.arange(len(f))):
        raise ValueError("Expected consecutive equally spaced frequency bins")
    fields = np.asarray(fields)
    if len(fields) != len(f):
        raise ValueError("The first field dimension must match the frequencies")
    flat = fields.reshape(len(f), -1)
    if wavelet is not None:
        flat = flat * np.asarray(wavelet).reshape(len(f), 1)
    dt = t[1] - t[0] if len(t) > 1 else 0.0
    ratio = Fraction(float(df * dt)).limit_denominator(1000000)
    stride, nfft = (ratio.numerator, ratio.denominator)
    native = t[0] + np.arange(len(t)) * stride / (nfft * df)
    regular = (
        np.array_equal(t, native)
        or np.array_equal(t, t[0] + np.arange(len(t)) * (stride / (nfft * df)))
        or np.array_equal(t, np.linspace(t[0], native[-1], len(t)))
    )
    if stride > 0 and regular and (nfft >= len(f)):
        envelope = flat if t[0] == 0 else flat * np.exp(-2j * np.pi * (f - f[0]) * t[0])[:, None]
        transformed = np.fft.fft(envelope, n=nfft, axis=0)
        ix = np.arange(len(t)) * stride % nfft
        wave = 2 * df * np.real(transformed[ix] * np.exp(-2j * np.pi * f[0] * t)[:, None])
    else:
        wave = np.empty((len(t), flat.shape[1]))
        for start in range(0, len(t), 128):
            sl = slice(start, start + 128)
            wave[sl] = 2 * df * np.real(np.exp(-2j * np.pi * t[sl, None] * f) @ flat)
    return wave.reshape((len(t),) + fields.shape[1:])


def positive_bin_waveform(fields, df, wavelet, nfft, samples, *, first_bin=1):
    fields = np.asarray(fields)
    if (
        first_bin < 0
        or first_bin + len(fields) > nfft // 2 + 1
        or (not 0 < samples <= nfft)
        or (df <= 0)
    ):
        raise ValueError("Invalid bin range, time sample count or frequency spacing")
    flat = fields.reshape(len(fields), -1)
    half = np.zeros((nfft // 2 + 1, flat.shape[1]), complex)
    half[first_bin : first_bin + len(fields)] = np.asarray(wavelet).reshape(-1, 1) * flat
    wave = np.fft.irfft(half, n=nfft, axis=0)[:samples] * (nfft * df)
    return wave.reshape((samples,) + fields.shape[1:])
