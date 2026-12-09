from ..model import _geometry
from ..radar import _ptam_fields, _uniform_fields
from .fields import _spectrum


def _prepare_spectrum(model, depth):
    geom = _geometry(model, depth)

    def evaluate(omega, k, mode, secondary):
        return _spectrum(model, omega, k, geom, mode, secondary)

    return evaluate


def uniform_fields(model, frequencies, x, z, k, weights, *, secondary=False):
    return _uniform_fields(
        _prepare_spectrum, model, frequencies, x, z, k, weights, secondary=secondary
    )


def ptam_fields(model, frequencies, x, z, dk, initial_counts, capacity, *, secondary=False):
    return _ptam_fields(
        _prepare_spectrum,
        model,
        frequencies,
        x,
        z,
        dk,
        initial_counts,
        capacity,
        secondary=secondary,
    )
