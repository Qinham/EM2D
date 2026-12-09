from functools import partial

from ..radar import _prepare_cartesian, _ptam_fields, _uniform_fields
from .spectrum import spectrum

_prepare_spectrum = partial(_prepare_cartesian, spectrum)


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
