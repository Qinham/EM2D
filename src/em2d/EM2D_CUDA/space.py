import numpy as np

from ..model import source_parts
from .support import DATA, ROOT, geometry, launch_grt, mode_of, source_geometry

MAX_POINTS = 1048576
SPACE_DLF = 0
SPACE_QUADRATURE = 1


def leggauss(n):
    if n == 256:
        return np.load(DATA / "leggauss_256.npy", allow_pickle=False)
    return np.polynomial.legendre.leggauss(n)


class SpaceRequest:
    def __init__(self, m, rt):
        self.m, self.rt = m, rt
        self.mode = mode_of(m)
        self.polarization = {1: "tm", 2: "te", 3: "both"}[self.mode]
        src, sg = source_geometry(m)
        self.static = [m.material, src, np.diff(m.edges), sg]
        self.shared = rt.compile(ROOT / "fourier.cu", 1)
        self.space = rt.function(self.shared, f"space_{self.polarization}")

    def _launch_spectrum(self, shape, varying, z, buffers, nodes, w, coef, secondary, spectra):
        m, rt = self.m, self.rt
        r, rg = geometry(m, np.array([z]))
        mat, source, thick, sourcegeom = buffers[:4]
        launch_grt(
            rt,
            m,
            z,
            self.mode,
            shape,
            varying,
            (r, rg),
            (mat, coef, source, thick, sourcegeom, nodes, w),
            secondary,
            spectra,
        )

    def evaluate(
        self,
        omega,
        k,
        weights,
        x,
        mapping,
        z,
        method,
        secondary,
        output=None,
        ragged=None,
        recipe=None,
        extra_arrays=(),
        extra_sizes=(),
        retain=False,
    ):
        m, rt = (self.m, self.rt)
        nf = len(omega)
        nr = len(x)
        if recipe is None:
            varying = int(k.ndim == 3)
            ns, nk = k.shape[-2:]
            arrays = self.static + [k, omega, weights, x, mapping]
        else:
            low2, delta, constants = recipe
            ns = 1
            varying = 1
            ng = constants.shape[1]
            intervals = low2.shape[1]
            nk = ng * intervals
            arrays = self.static + [omega, x, mapping, low2, delta, constants]
        vertical = int(m.source[5] != 0)
        if ragged is not None:
            arrays.extend(ragged)
        sizes = [nf * m.layers * 11 * 16, nf * ns * nk * 6 * 16]
        if recipe is not None:
            sizes.extend([nf * nk * 8, nf * nk * 8])
        packed = recipe is not None and nr >= 16
        if packed:
            sizes.append(nf * nk * (6 if self.mode == 3 else 3) * 16)
        if output is None:
            sizes.append(nf * nr * 6 * 16)
        field_index = len(sizes) - 1
        arrays.extend(extra_arrays)
        sizes.extend(extra_sizes)
        buffers, work = rt.arena(arrays, sizes)
        if recipe is None:
            nodes, w, wt, xx, mp = buffers[4:9]
        else:
            w, xx, mp, low2_gpu, delta_gpu, constants_gpu = buffers[4:10]
            nodes, wt = work[2:4]
        coef, spectra = work[:2]
        fields = work[field_index] if output is None else output
        handed_off = False
        try:
            if recipe is not None:
                rt.launch(
                    rt.function(self.shared, "generate_quadrature"),
                    (nf * nk + 127) // 128,
                    128,
                    [nf, intervals, ng, low2_gpu, delta_gpu, constants_gpu, nodes, wt],
                )
            self._launch_spectrum(
                (nf, ns, nk), varying, z, buffers, nodes, w, coef, secondary, spectra
            )
            if ragged is not None:
                fn = rt.function(self.shared, f"space_ragged_{self.polarization}")
                quad, counts, methods = buffers[9:12]
                rt.launch(
                    fn,
                    nf * nr,
                    128,
                    [
                        nf,
                        ns * nk,
                        nr,
                        float(m.source[2]),
                        spectra,
                        nodes,
                        wt,
                        quad,
                        xx,
                        mp,
                        counts,
                        methods,
                        vertical,
                        fields,
                    ],
                )
            elif packed:
                pdata = work[4]
                mask = {1: 21, 2: 42, 3: 63}[self.mode]
                rt.launch(
                    rt.function(self.shared, "pack_integrands"),
                    (nf * nk + 255) // 256,
                    256,
                    [nf, nk, mask, spectra, wt, pdata],
                )
                fn = rt.function(self.shared, f"space_warp_{self.polarization}")
                rt.launch(
                    fn,
                    (nf * nr + 3) // 4,
                    128,
                    [nf, nk, nr, float(m.source[2]), pdata, nodes, xx, vertical, fields],
                )
            else:
                if recipe is not None and nr == 1 and (x[0] == 0):
                    fn = rt.function(self.shared, f"space_zero_{self.polarization}")
                elif method == SPACE_QUADRATURE and nr >= 16:
                    fn = rt.function(self.shared, f"space_fast_{self.polarization}")
                else:
                    fn = self.space
                args = [
                    nf,
                    ns,
                    nk,
                    nr,
                    method,
                    varying,
                    float(m.source[2]),
                    spectra,
                    nodes,
                    wt,
                    xx,
                    mp,
                    vertical,
                    fields,
                ]
                rt.launch(fn, nf * nr, 128, args)
            if retain:
                handed_off = True
                return (fields, buffers, work)
            if output is None:
                return fields.download((nf, nr, 6), np.complex128)
        finally:
            if not handed_off:
                for b in buffers + work:
                    b.close()


def csem_value(m, f, x, z, weights, rt, secondary=False, chunk=1024):
    if np.count_nonzero(m.source[3:]) != 1:
        value = np.zeros((len(f), len(x), 6), np.complex128)
        for part in source_parts(m):
            value += csem_value(part, f, x, z, weights, rt, secondary, chunk)
        return value
    f = np.asarray(f, float)
    x = np.asarray(x, float) - m.source[0]
    z = np.broadcast_to(z, x.shape)
    result = np.zeros((len(f), len(x), 6), complex)
    req = SpaceRequest(m, rt)
    for zz in np.unique(z):
        ix = np.flatnonzero((z == zz) & (abs(x) >= 0.08))
        near = np.flatnonzero((z == zz) & (abs(x) < 0.08))
        if len(ix) and len(near):
            distance, inverse = np.unique(abs(x[ix]), return_inverse=True)
            nk = len(weights)
            ntotal = len(distance) * nk + 256
            if ntotal <= MAX_POINTS:
                a, b = leggauss(256)
                t = (a + 1) / 2
                scale = 1 / max(abs(float(zz) - m.source[1]), 1)
                kk = np.concatenate(
                    [(weights[None, :, 0] / distance[:, None]).ravel(), scale * t / (1 - t)]
                )[None, :]
                qw = b / 2 * scale / (1 - t) ** 2
                targets = np.r_[ix, near]
                starts = np.r_[inverse * nk, np.full(len(near), len(distance) * nk)].astype(
                    np.int32
                )
                counts = np.r_[np.full(len(ix), nk), np.full(len(near), 256)].astype(np.int32)
                methods = np.full(len(targets), SPACE_QUADRATURE, dtype=np.int32)
                methods[: len(ix)] = SPACE_DLF
                step = max(1, min(len(f), chunk, MAX_POINTS // ntotal))
                for lo in range(0, len(f), step):
                    value = req.evaluate(
                        2 * np.pi * f[lo : lo + step],
                        kk,
                        weights,
                        x[targets],
                        starts,
                        float(zz),
                        SPACE_DLF,
                        secondary,
                        ragged=(qw, counts, methods),
                    )
                    result[lo : lo + len(value), targets] = value
                continue
        if len(ix):
            distance, inverse = np.unique(abs(x[ix]), return_inverse=True)
            nk = len(weights)
            nfblock = max(1, min(len(f), chunk, MAX_POINTS // nk))
            nrblock = max(1, MAX_POINTS // (nfblock * nk))
            for lo in range(0, len(f), nfblock):
                for ri in range(0, len(distance), nrblock):
                    chosen = (inverse >= ri) & (inverse < ri + nrblock)
                    target = ix[chosen]
                    k = weights[None, :, 0] / distance[ri : ri + nrblock, None]
                    value = req.evaluate(
                        2 * np.pi * f[lo : lo + nfblock],
                        k,
                        weights,
                        x[target],
                        (inverse[chosen] - ri).astype(np.int32),
                        float(zz),
                        SPACE_DLF,
                        secondary,
                    )
                    result[lo : lo + len(value), target] = value
        if len(near):
            a, b = leggauss(256)
            t = (a + 1) / 2
            scale = 1 / max(abs(float(zz) - m.source[1]), 1)
            k = (scale * t / (1 - t))[None, :]
            ww = b / 2 * scale / (1 - t) ** 2
            for lo in range(0, len(f), chunk):
                value = req.evaluate(
                    2 * np.pi * f[lo : lo + chunk],
                    k,
                    ww,
                    x[near],
                    np.zeros(len(near), np.int32),
                    float(zz),
                    SPACE_QUADRATURE,
                    secondary,
                )
                result[lo : lo + len(value), near] = value
    return result
