import numpy as np

from ..model import source_parts
from .fft import CufftPlan
from .runtime import BorrowedBuffer, Buffer
from .space import MAX_POINTS, SPACE_QUADRATURE, SpaceRequest
from .support import DATA, ROOT, mode_of


def quadrature_recipes(d, n=192):
    if n == 192:
        constants = np.frombuffer(
            (DATA / "scipy_legendre_192_recipe.bin").read_bytes(), dtype=np.float64
        ).reshape(4, 192)
    else:
        from scipy.special import roots_legendre

        a, w = roots_legendre(n)
        theta = (a + 1) * np.pi / 4
        sine = np.sin(theta)
        cosine = np.cos(theta)
        wt = w * np.pi / 4
        constants = np.ascontiguousarray(np.stack([sine**2, sine, cosine, wt]))
    omega = 2 * np.pi * np.asarray(d["f"], float)
    result = []
    for m in d["models"]:
        base = np.unique(np.sqrt(m.material[0] * m.material[4]))
        base = base[base > 0]
        critical = omega[:, None] * base[None, :]
        distance = abs(float(d["z"]) - m.source[1])
        if d["secondary"]:
            distance = max(distance, abs(m.source[1]) * 2)
        distance = max(distance, 0.01)
        maximum = (
            np.sqrt(critical[:, -1] ** 2 + (60 / distance) ** 2)
            if len(base)
            else np.full(len(omega), 60 / distance)
        )
        cuts = np.column_stack((np.zeros(len(omega)), critical, maximum))
        low = cuts[:, :-1]
        high = cuts[:, 1:]
        result.append(
            (
                np.ascontiguousarray(low * low),
                np.ascontiguousarray(high * high - low * low),
                constants,
            )
        )
    return result


def time_synthesis_device(fb, nm, nf, nr, d, rt, expansion=None, prepared=None):
    if d["ns"] is None:
        return fb.download((nm, nf, nr, 6), np.complex128)
    ns = d["ns"]
    observe = d["observe"] or ns
    df = float(d["f"][1] - d["f"][0])
    start = round(d["f"][0] / df)
    modes = {mode_of(m) for m in d["models"]}
    mask = 21 if modes == {1} else 42 if modes == {2} else 63
    na = 6 if mask == 63 else 3
    module = rt.compile(ROOT / "fourier.cu", 1)
    pad = rt.function(module, "pad_half")
    real = rt.function(module, "time_from_real")
    folded = expansion is not None
    nfull = nr
    arrays = [2 * np.pi * d["f"]]
    if folded:
        inverse, signs, nfull = expansion
        arrays.extend([inverse.astype(np.int32), signs])
    else:
        arrays.extend([np.empty(0, np.int32), np.empty(0, np.float64)])
    sizes = [(ns // 2 + 1) * nm * nr * na * 16, ns * nm * nr * na * 8]
    if folded:
        sizes.append(nm * nf * nfull * 6 * 16)
    sizes.append(observe * nm * nfull * 6 * 8)
    if prepared is None:
        inputs, work = rt.arena(arrays, sizes)
        fft = None
    else:
        inputs, work, fft = prepared
    wb, mp, sg = inputs
    half, signal = work[:2]
    out = work[-1]
    try:
        if fft is None:
            fft = CufftPlan(rt, ns, nm * nr * na)
        n = (ns // 2 + 1) * nm * nr * na
        fc, t0 = d["wave"] or (0.0, 0.0)
        rt.launch(
            pad,
            (n + 255) // 256,
            256,
            [ns, nm, nf, nr, start, wb, fb, float(fc), float(t0), mask, half],
        )
        fft.run(half, signal)
        n = observe * nm * nfull * 6
        rt.launch(
            real,
            (n + 255) // 256,
            256,
            [ns, observe, nm, nfull, nr, df, mask, int(folded), mp, sg, signal, out],
        )
        if not folded:
            return (
                fb.download((nm, nf, nr, 6), np.complex128),
                np.arange(observe) / (ns * df),
                out.download((observe, nm, nr, 6)),
            )
        else:
            n = nm * nf * nfull * 6
            fullF = work[2]
            rt.launch(
                rt.function(module, "expand_frequency"),
                (n + 255) // 256,
                256,
                [nm, nf, nfull, nr, mp, sg, fb, fullF],
            )
            owner = out.owner.buffer
            start_offset = fullF.ptr.value - owner.ptr.value
            packet = BorrowedBuffer(owner, start_offset, owner.size - start_offset)
            raw = packet.download((packet.size,), np.uint8)
            uoffset = out.ptr.value - fullF.ptr.value
            F = np.ndarray((nm, nf, nfull, 6), dtype=np.complex128, buffer=raw)
            u = np.ndarray((observe, nm, nfull, 6), dtype=np.float64, buffer=raw, offset=uoffset)
            return (F, np.arange(observe) / (ns * df), u)
    finally:
        if prepared is None:
            if fft is not None:
                fft.close()
            for b in inputs + work:
                b.close()


def fixed_value(d, rt):
    if any(np.count_nonzero(m.source[3:]) != 1 for m in d["models"]):
        allF = []
        allU = []
        times = None
        for m in d["models"]:
            F = None
            u = None
            for part in source_parts(m):
                q = dict(d, models=[part])
                v = fixed_value(q, rt)
                if d["ns"] is None:
                    F = v.copy() if F is None else F + v
                else:
                    ff, t, uu = v
                    F = ff.copy() if F is None else F + ff
                    u = uu.copy() if u is None else u + uu
                    times = t
            if F is None:
                F = np.zeros((1, len(d["f"]), len(d["x"]), 6), np.complex128)
            allF.append(F)
            if d["ns"] is not None:
                observe = d["observe"] or d["ns"]
                df = float(d["f"][1] - d["f"][0])
                if u is None:
                    u = np.zeros((observe, 1, len(d["x"]), 6))
                    times = np.arange(observe) / (d["ns"] * df)
                allU.append(u)
        F = np.concatenate(allF, axis=0)
        return F if d["ns"] is None else (F, times, np.concatenate(allU, axis=1))
    recipes = quadrature_recipes(d, d["integration_order"])
    nf = len(d["f"])
    nr = len(d["x"])
    nm = len(d["models"])
    if d["ns"] is None:
        F = np.empty((nm, nf, nr, 6), complex)
        for mi, m in enumerate(d["models"]):
            low2, delta, constants = recipes[mi]
            nk = low2.shape[1] * constants.shape[1]
            step = max(1, min(nf, 1024, MAX_POINTS // nk))
            req = SpaceRequest(m, rt)
            for lo in range(0, nf, step):
                value = req.evaluate(
                    2 * np.pi * d["f"][lo : lo + step],
                    None,
                    None,
                    np.asarray(d["x"]) - m.source[0],
                    np.zeros(nr, np.int32),
                    float(d["z"]),
                    SPACE_QUADRATURE,
                    d["secondary"],
                    recipe=(low2[lo : lo + step], delta[lo : lo + step], constants),
                )
                F[mi, lo : lo + len(value)] = value
        return F
    centers = {float(m.source[0]) for m in d["models"]}
    fold = len(centers) == 1
    relative = np.asarray(d["x"]) - d["models"][0].source[0]
    if fold:
        canonical, inverse = np.unique(abs(relative), return_inverse=True)
        folded = len(canonical) < nr
    else:
        folded = False
    nc = len(canonical) if folded else nr
    expansion = None
    if folded:
        signs = np.ones((nm, nr, 6))
        for mi, m in enumerate(d["models"]):
            parity = np.array([-1, -1, 1, -1, -1, 1] if m.source[5] else [1, 1, -1, 1, 1, -1])
            signs[mi, relative < 0, :] = parity
        expansion = (inverse, signs, nr)
    if folded and nm == 1:
        m = d["models"][0]
        low2, delta, constants = recipes[0]
        nk = low2.shape[1] * constants.shape[1]
        if nf <= 1024 and nf * nk <= MAX_POINTS:
            req = SpaceRequest(m, rt)
            ns = d["ns"]
            nt = d["observe"] or ns
            na = 3
            fft = None
            owned = []
            try:
                fft = CufftPlan(rt, ns, nc * na)
                sizes = [
                    (ns // 2 + 1) * nc * na * 16,
                    ns * nc * na * 8,
                    nf * nr * 6 * 16,
                    nt * nr * 6 * 8,
                ]
                fields, buffers, work = req.evaluate(
                    2 * np.pi * d["f"],
                    None,
                    None,
                    canonical,
                    np.zeros(nc, np.int32),
                    float(d["z"]),
                    SPACE_QUADRATURE,
                    d["secondary"],
                    recipe=recipes[0],
                    extra_arrays=[inverse.astype(np.int32), signs],
                    extra_sizes=sizes,
                    retain=True,
                )
                owned = buffers + work
                return time_synthesis_device(
                    fields,
                    1,
                    nf,
                    nc,
                    d,
                    rt,
                    expansion,
                    prepared=([buffers[4], buffers[-2], buffers[-1]], work[-4:], fft),
                )
            finally:
                if fft is not None:
                    fft.close()
                for b in owned:
                    b.close()
    fb = Buffer(rt, nm * nf * nc * 6 * 16)
    try:
        for mi, m in enumerate(d["models"]):
            low2, delta, constants = recipes[mi]
            nk = low2.shape[1] * constants.shape[1]
            step = max(1, min(nf, 1024, MAX_POINTS // nk))
            req = SpaceRequest(m, rt)
            xx = canonical if folded else np.asarray(d["x"]) - m.source[0]
            for lo in range(0, nf, step):
                count = min(step, nf - lo)
                view = BorrowedBuffer(fb, (mi * nf + lo) * nc * 6 * 16, count * nc * 6 * 16)
                req.evaluate(
                    2 * np.pi * d["f"][lo : lo + step],
                    None,
                    None,
                    xx,
                    np.zeros(nc, np.int32),
                    float(d["z"]),
                    SPACE_QUADRATURE,
                    d["secondary"],
                    output=view,
                    recipe=(low2[lo : lo + step], delta[lo : lo + step], constants),
                )
        result = time_synthesis_device(fb, nm, nf, nc, d, rt, expansion)
    finally:
        fb.close()
    return result
