# EM2D

EM2D is a semi-analytical solver for the six electromagnetic field components of 2D electric and magnetic line sources in horizontally layered media with vertical transverse isotropy (VTI).

## Quick start

Install EM2D from the project root using Python 3.12. CSEM example 03 uses `EM2D_CPU` and writes a `(1, 121, 6)` field array to `fields.npz` for one frequency, 121 receivers, and six field components. [Model 03 input](examples/03.json)

```shell
python -m pip install .
python -m em2d examples/03.json fields.npz
```

## Example models

The nine example JSON input files define the layered model, source, receivers, and survey settings for each case and use `EM2D_CPU` by default.

| Method | Input | Benchmark source |
| --- | --- | --- |
| CSEM | [01](examples/01.json) | Key (2009), synthetic inversion tests |
| CSEM | [03](examples/03.json) | Hunziker et al. (2015), Example 2 |
| CSEM | [L07V](examples/L07V.json) | Løseth and Ursin (2007), Section 13 |
| TEM | [09](examples/09.json) | Heagy et al. (2017), Section 5.1 |
| TEM | [11](examples/11.json) | Slob et al. (2010), Section 5 |
| TEM | [14](examples/14.json) | Killingbeck et al. (2020), Section 4 |
| GPR | [19](examples/19.json) | Lambot et al. (2006), Section 3.2.1 |
| GPR | [20](examples/20.json) | Minet et al. (2010), numerical experiments |
| GPR | [21](examples/21.json) | Hunziker et al. (2015), Example 3 |

## Select the solver

Set the top-level `backend` field in the survey JSON to choose the solver for the entire survey.

| Backend | Implementation |
| --- | --- |
| `2D-empymod` | [Reference solver](src/em2d/2D-empymod/) using empymod's modal Green's functions at `ky = 0`. Install the `reference` extra. |
| `EM2D_CPU` | [CPU solver](src/em2d/EM2D_CPU/) using the double-precision Numba Cartesian spectral kernel. |
| `EM2D_CUDA` | [CUDA solver](src/em2d/EM2D_CUDA/) using the double-precision LAC/GRT kernel on an NVIDIA GPU. The supplied launcher supports Windows and uses the NVIDIA driver and NVRTC. Its native radar FFT also uses cuFFT. |

To compare the three solvers on the same input, install the `reference` extra and run each backend explicitly.

```shell
python -m pip install ".[reference]"
python -m em2d examples/03.json reference.npz --backend 2D-empymod
python -m em2d examples/03.json cpu.npz --backend EM2D_CPU
python -m em2d examples/03.json gpu.npz --backend EM2D_CUDA
```

An explicit `--backend` flag or Python `backend=` argument overrides the JSON field. A missing, unknown, or unavailable backend raises an error. Successful runs record the selected name in the output NPZ under `backend`.

## Python interface

```python
import json
from pathlib import Path

import em2d

request = json.loads(Path("examples/03.json").read_text(encoding="utf-8"))
result = em2d.solve(request)
print(result["backend"].item(), result["fields"].shape)
```

For direct array input, pass `backend=` to `em2d.frequency_fields`, `em2d.step_fields`, `em2d.uniform_fields`, or `em2d.ptam_fields`.

## Model and surveys

A model uses one material column per layer, with rows `eps_h, eps_v, sigma_h, sigma_v, mu_h, mu_v` in SI units. The source is `[x, z, strength, nx, ny, nz]`. Coordinates are in metres, depth increases downwards, and frequencies are in Hz.

Set `survey.type` to `csem`, `tem`, or `gpr` to select the survey method. The top-level `backend` field selects the solver. Each NPZ includes receiver coordinates, sampling frequencies or times, and component names. The optional `em2d-matlab` command reads an existing MAT model using SciPy.

### CSEM (controlled-source electromagnetics)

Set `survey.type` to `csem` and provide `frequencies_hz`. The solver returns the frequency-domain response in the complex `fields` array with shape `(n_frequencies, n_receivers, 6)`. The last axis stores `Ex, Ey, Ez, Hx, Hy, Hz` in that order. With `EM2D_CUDA`, the GPU evaluates both the layered spectra and the spatial integral.

### TEM (transient electromagnetics)

Set `survey.type` to `tem` and provide observation times in seconds in `times_s`. Omit `pulse` for a step-off response. Set `derivative` to `true` to return its time derivative. For a pulsed source, provide a `pulse` object containing `knots_s`, `current`, `signs`, and `interval_s`. The solver returns the time derivative of the field response.

Magnetic outputs default to `B` for the field or `dB/dt` for its derivative. Set `convert_b` to `false` to output `H` or `dH/dt`. All three survey backends use the 81-point Key time filter by default. With `EM2D_CUDA`, the GPU computes the spatial fields and the host applies the time filter.

### GPR (ground-penetrating radar)

Set `survey.type` to `gpr` and provide sampling frequencies in `frequencies_hz`. Select `uniform` or `ptam` for `integration.method` and `band` or `irfft` for `synthesis.method`. The selected solver computes the wavenumber spectra. On the host, the survey interface integrates the spectra and synthesizes the time traces. The interface returns complex frequency-domain fields in `frequency_fields` and time-domain radar traces in `fields`.

## Authors and license

Copyright 2026 Qinhan Ren, Hengxin Ren, Xu-zhen Zheng, Peng Han, and Xiaofei Chen.  
Department of Earth and Space Sciences, Southern University of Science and Technology.  
Hengxin Ren is the corresponding author (renhx@sustech.edu.cn).

Original EM2D source code is available under the [Apache License 2.0](LICENSE). The accompanying preprint retains its Non Exclusive No Reuse License.

The Key and Werthmüller filter tables come from [libdlf 0.3.0](https://github.com/emsig/libdlf) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Each table includes its author and paper reference.
