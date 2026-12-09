"""Run an SI-unit survey supplied as a Python dictionary or decoded JSON."""

import numpy as np

from . import api
from .model import FIELD_NAMES, Model, _vector
from .transforms import band_waveform, positive_bin_waveform


def _pulse_derivative(model, time, x, z, pulse, options, solver):
    if not isinstance(pulse, dict):
        raise TypeError(
            "A TEM pulse must be an object with knots_s, current, signs, and interval_s"
        )
    knots = _vector(pulse["knots_s"], "current knots")
    current = _vector(pulse["current"], "current")
    signs = _vector(pulse["signs"], "pulse signs")
    interval = float(pulse["interval_s"])
    if (
        len(knots) < 2
        or len(knots) != len(current)
        or np.any(np.diff(knots) <= 0)
        or not np.isfinite(interval)
        or interval <= 0
        or np.any(time <= 0)
    ):
        raise ValueError(
            "Expected increasing current knots, matching currents and positive times/interval"
        )
    active = np.flatnonzero(np.diff(current))
    if not active.size:
        return np.zeros((len(time), len(x), 6))
    edges = np.stack((knots[active], knots[active + 1]), axis=-1)
    slopes = np.diff(current)[active] / np.diff(knots)[active]
    lag = (
        time[:, None, None, None]
        + knots[-1]
        + np.arange(len(signs))[None, :, None, None] * interval
        - edges[None, None]
    )
    v = solver.step_fields(model, lag.ravel(), x, z, **options)
    v = v.reshape(lag.shape + (len(x), 6))
    delta = (v[..., 1, :, :] - v[..., 0, :, :]) * slopes[None, None, :, None, None]
    return np.sum(delta * signs[None, :, None, None, None], axis=(1, 2))


def _radar_spectrum(model, f, x, z, survey, solver):
    rule = survey["integration"]
    secondary = survey.get("secondary", False)
    if rule["method"] == "ptam":
        spectra, used = solver.ptam_fields(
            model,
            f,
            x,
            z,
            rule["dk_rad_m"],
            rule["initial_counts"],
            rule["capacity"],
            secondary=secondary,
        )
        return spectra, {"used_k_nodes": used}
    if rule["method"] != "uniform":
        raise ValueError("Radar integration method must be 'uniform' or 'ptam'")
    if "k_rad_m" in rule:
        k, weights = rule["k_rad_m"], rule["weights"]
    else:
        dk, count = rule["dk_rad_m"], rule["count"]
        if not np.isfinite(dk) or dk <= 0 or not isinstance(count, int) or count < 2:
            raise ValueError("Expected positive dk_rad_m and a node count of at least two")
        k = dk * np.arange(count)
        weights = np.full(count, float(dk))
        first, last = rule["endpoint_factors"]
        weights[[0, -1]] *= [first, last]
    return solver.uniform_fields(model, f, x, z, k, weights, secondary=secondary), {}


def _radar_waveform(f, spectra, signal):
    wavelet = None
    if "wavelet" in signal:
        wavelet = signal["wavelet"]
        if isinstance(wavelet, dict):
            wavelet = np.asarray(wavelet["real"]) + 1j * np.asarray(wavelet["imag"])
        wavelet = np.asarray(wavelet, dtype=complex)
        if wavelet.shape != f.shape or not np.isfinite(wavelet).all():
            raise ValueError("Expected one finite wavelet coefficient per frequency")
    if signal["method"] == "band":
        t = _vector(signal["times_s"], "times_s")
        fields = band_waveform(f, spectra, t, wavelet)
    elif signal["method"] == "irfft":
        first, nfft, samples = signal.get("first_bin", 1), signal["nfft"], signal["samples"]
        if len(f) < 2 or not all(isinstance(i, int) for i in (first, nfft, samples)):
            raise ValueError(
                "IRFFT requires at least two frequencies and integer FFT bin/sample counts"
            )
        df = f[1] - f[0]
        if df <= 0 or not np.array_equal(f, (first + np.arange(len(f))) * df):
            raise ValueError(
                "IRFFT frequencies must occupy their specified consecutive physical bins"
            )
        wavelet = np.ones(len(f)) if wavelet is None else wavelet
        fields = positive_bin_waveform(
            spectra.conj(), df, wavelet.conj(), nfft, samples, first_bin=first
        )
        t = np.arange(samples) / (nfft * df)
    else:
        raise ValueError("Radar synthesis method must be 'band' or 'irfft'")
    return t, fields


def solve(request, *, backend=None):
    if isinstance(request, dict):
        selected = request.get("backend") if backend is None else backend
        with api._open_solver(selected) as solver:
            return _solve(request, solver)
    raise ValueError("Expected a survey request object")


def _solve(request, solver):
    model = Model.from_json(request["model"])
    receivers, survey = request["receivers"], request["survey"]
    if not isinstance(survey, dict):
        raise TypeError("survey must be an object with type 'csem', 'tem', or 'gpr'")
    x = _vector(receivers["x_m"], "receiver x")
    z = np.broadcast_to(np.asarray(receivers["z_m"], float), x.shape)
    kind = survey.get("type")
    names = FIELD_NAMES
    if kind in ("csem", "frequency"):
        f = _vector(survey["frequencies_hz"], "frequencies_hz")
        v = solver.frequency_fields(
            model, f, x, z, survey.get("weights"), secondary=survey.get("secondary", False)
        )
        out = {"fields": v, "frequencies_hz": f}
    elif kind in ("tem", "stepoff", "pulse_derivative"):
        t = _vector(survey["times_s"], "times_s")
        options = {
            k: survey[k]
            for k in ("weights", "time_filter", "bandwidth", "convert_b", "mu0")
            if k in survey
        }
        pulsed = kind == "pulse_derivative" or (kind == "tem" and "pulse" in survey)
        if pulsed:
            v = _pulse_derivative(model, t, x, z, survey.get("pulse"), options, solver)
        else:
            v = solver.step_fields(
                model, t, x, z, derivative=survey.get("derivative", False), **options
            )
        if options.get("convert_b", True):
            names = ("Ex", "Ey", "Ez", "Bx", "By", "Bz")
        if pulsed or survey.get("derivative", False):
            names = tuple(f"d{component}/dt" for component in names)
        out = {"fields": v, "times_s": t}
    elif kind in ("gpr", "radar"):
        f = _vector(survey["frequencies_hz"], "frequencies_hz")
        spectra, out = _radar_spectrum(model, f, x, z, survey, solver)
        t, fields = _radar_waveform(f, spectra, survey["synthesis"])
        out.update(fields=fields, frequency_fields=spectra, frequencies_hz=f, times_s=t)
    else:
        raise ValueError("Set survey.type to 'csem', 'tem', or 'gpr'")
    return dict(out, x_m=x, z_m=z, components=np.asarray(names), backend=np.asarray(solver.name))
