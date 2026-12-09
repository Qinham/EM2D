from dataclasses import dataclass

import numpy as np

FIELD_NAMES = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")


@dataclass
class Model:
    interfaces: np.ndarray
    material: np.ndarray
    source: np.ndarray
    source_type: str = "EC"

    def __post_init__(self):
        self.interfaces = _vector(self.interfaces, "interfaces", allow_empty=True)
        self.material = np.ascontiguousarray(self.material, dtype=float)
        self.source = _vector(self.source, "source")
        self.source_type = self.source_type.upper()
        if self.source_type not in ("EC", "MC") or self.source.shape != (6,):
            raise ValueError("Expected EC or MC and six source parameters")
        if np.any(np.diff(self.interfaces) <= 0):
            raise ValueError("Interface depths must increase strictly")
        self.layers = len(self.interfaces) + 1
        if self.material.shape != (6, self.layers) or not np.all(np.isfinite(self.material)):
            raise ValueError("Expected six finite material rows, one column per layer")
        if np.any(self.material < 0) or np.any(self.material[4:] == 0):
            raise ValueError("Expected nonnegative material parameters and positive permeability")
        if np.any((self.material[:2] == 0) & (self.material[2:4] == 0)):
            raise ValueError("The horizontal and vertical complex permittivities must be nonzero")
        self.edges = np.r_[-np.inf, self.interfaces, np.inf]
        self.source_layer = int(np.searchsorted(self.interfaces, self.source[1], side="right"))
        self.kind = int(self.source_type == "MC")

    @classmethod
    def from_matlab(cls, path, *, strength=None):
        """Optional import of a legacy MAT file, using SciPy's file reader."""
        from scipy.io import loadmat

        p = loadmat(path, squeeze_me=True)
        edges = np.atleast_1d(p["layer_depth"] if "layer_depth" in p else p["z"])
        rows = []
        for name in ("epsilo", "Cond", "miu"):
            for axis in ("h", "v"):
                keys = (name + "_" + axis, name + axis.upper(), name)
                key = next((key for key in keys if key in p), None)
                if key is None:
                    raise ValueError(f"Missing MATLAB material array {name}_{axis}")
                rows.append(np.atleast_1d(p[key]))
        if strength is None:
            strength = p.get("AmpSour", 1.0)
        source = [p["x_source"], p["z_source"], strength, p["nx"], p["ny"], p["nz"]]
        model = cls(edges[1:-1], np.vstack(rows), source, str(p.get("SourceType", "EC")))
        return (model, np.atleast_1d(p["o"]) / (2 * np.pi), p["z_receiver"])

    @classmethod
    def from_json(cls, config):
        medium = config["medium"]
        arrays = [
            medium[key] for key in ("epsilon_h", "epsilon_v", "sigma_h", "sigma_v", "mu_h", "mu_v")
        ]
        source = config["source"]
        return cls(
            config["interfaces_m"],
            arrays,
            [source["x_m"], source["z_m"], source.get("amplitude", 1.0), *source["orientation"]],
            source["type"],
        )


def _vector(a, name, allow_empty=False):
    a = np.atleast_1d(np.asarray(a, dtype=np.float64))
    if a.ndim != 1 or (not allow_empty and (not len(a))) or (not np.isfinite(a).all()):
        raise ValueError(f"{name} must be a finite vector")
    return np.ascontiguousarray(a)


def _omega(f):
    f = _vector(f, "frequency")
    if np.any(f <= 0):
        raise ValueError("Frequencies must be positive (Hz)")
    return 2 * np.pi * f


def _geometry(model, z, source_plane="average"):
    if not np.isfinite(z):
        raise ValueError("Receiver depth must be finite")
    if source_plane not in ("average", "below", "above"):
        raise ValueError("source_plane must be average, below or above")
    zs = model.source[1]
    s = model.source_layer
    r = int(np.searchsorted(model.interfaces, z, side="right"))
    thickness = np.diff(model.edges)
    distances = np.empty((4, len(thickness)))
    distances[:2] = thickness
    distances[0, s] = zs - model.edges[s]
    distances[1, s] = model.edges[s + 1] - zs
    distances[2:] = 0.0
    distances[2, r] = z - (zs if r == s and z >= zs else model.edges[r])
    distances[3, r] = (zs if r == s and z < zs else model.edges[r + 1]) - z
    plane = {"average": 1, "below": 2, "above": 3}[source_plane] if z == zs else 0
    return (model.material, distances, (s, r), z < zs, plane)


def _modes(model):
    nx, ny, nz = model.source[3:]
    magnetic = bool(model.kind)
    for tm, components in ((True, (0, 2, 4)), (False, (3, 5, 1))):
        horizontal = nx if tm != magnetic else ny
        if horizontal:
            yield (tm, False, horizontal, components)
        if nz and tm != magnetic:
            yield (tm, True, nz, components)


def source_parts(m):
    parts = []
    for axis in np.flatnonzero(m.source[3:]):
        src = m.source.copy()
        src[3:] = 0
        src[3 + axis] = m.source[3 + axis]
        parts.append(Model(m.interfaces, m.material, src, "MC" if m.kind else "EC"))
    return parts
