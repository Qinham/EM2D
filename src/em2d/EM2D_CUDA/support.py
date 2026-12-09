from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .runtime import SharedRuntime

ROOT = Path(__file__).resolve().parent / "kernels"
DATA = Path(__file__).resolve().parent / "data"


def read_filter(name):
    path = Path(name)
    if not path.is_file():
        path = DATA / (path.stem + ".txt")
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    return np.ascontiguousarray(np.loadtxt(path), dtype=np.float64)


def runtime_context(runtime):
    if runtime is None:
        return SharedRuntime()
    runtime.activate()
    return nullcontext(runtime)


def grt_module(rt, m, r, z, mode):
    defines = (
        ("SOURCE_MODE", mode),
        ("SOURCE_KIND", m.kind),
        ("SOURCE_LAYER", m.source_layer),
        ("RECEIVER_LAYER", r),
        ("RECEIVER_COPLANAR", z == m.source[1]),
        *zip(("SOURCE_HAS_X", "SOURCE_HAS_Y", "SOURCE_HAS_Z"), m.source[3:] != 0),
    )
    return rt.compile(ROOT / "grt.cu", m.layers, defines)


def geometry(model, z):
    z = np.asarray(z, dtype=np.float64).ravel()
    r = np.searchsorted(model.interfaces, z, side="right").astype(np.int32)
    d = np.column_stack((z - model.edges[r], model.edges[r + 1] - z))
    same = r == model.source_layer
    d[same & (z >= model.source[1]), 0] = z[same & (z >= model.source[1])] - model.source[1]
    d[same & (z < model.source[1]), 1] = model.source[1] - z[same & (z < model.source[1])]
    return (r, np.ascontiguousarray(d))


def mode_of(m):
    horizontal = m.source[3] != 0 or m.source[5] != 0
    axial = m.source[4] != 0
    tm, te = (horizontal, axial) if m.kind == 0 else (axial, horizontal)
    return int(tm) + 2 * int(te)


def source_geometry(m):
    src = m.source.copy()
    src[0] = 0
    sg = np.array(
        [m.source[1] - m.edges[m.source_layer], m.edges[m.source_layer + 1] - m.source[1]]
    )
    return src, sg


def launch_grt(rt, m, z, mode, shape, varying, receiver, inputs, secondary, out):
    nf, ns, nk = shape
    r, rg = receiver
    mat, coef, source, thick, sourcegeom, nodes, w = inputs
    module = grt_module(rt, m, int(r[0]), z, mode)
    rt.launch(
        rt.function(module, "prepare_layers"),
        (nf * m.layers + 127) // 128,
        128,
        [m.layers, nf, mat, w, coef],
    )
    args = [
        m.layers,
        m.source_layer,
        nf,
        ns,
        nk,
        varying,
        mat,
        coef,
        source,
        thick,
        sourcegeom,
        nodes,
        w,
        float(z),
        int(r[0]),
        float(rg[0, 0]),
        float(rg[0, 1]),
        int(secondary),
        out,
    ]
    rt.launch(rt.function(module, "grt_spectrum"), (nf * ns * nk + 127) // 128, 128, args)
