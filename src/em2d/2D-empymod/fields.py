from functools import partial

from .. import dlf as _space
from ..transforms import _step_fields
from .spectrum import spectrum

dlf = partial(_space.dlf, spectrum)
frequency_fields = partial(_space.frequency_fields, spectrum)
step_fields = partial(_step_fields, frequency_fields)
