import numpy as np
from numba import njit

from ..model import _geometry, _vector
from .modal import decay, outgoing_root

TOP_REF, TOP_RETURN, TOP_PATH, BOTTOM_REF, BOTTOM_RETURN, BOTTOM_PATH = range(6)


@njit(cache=True)
def _fold(q, admittance, spans, far, source, receiver, step, count, reflection, returning, path):
    for i in range(count):
        reflection[i], returning[i], path[i] = (0j, 0j, 1 + 0j)
    for near in range(far + step, source + step, step):
        adjacent = near - step
        need_path = (near - receiver) * step > 0
        first = adjacent == far
        d = spans[near]
        a_near, a_far = (admittance[near], admittance[adjacent])
        for i in range(count):
            p = decay(q[near, i], d)
            incident = q[near, i] * a_far
            other = q[adjacent, i] * a_near
            total, delta = (incident + other, incident - other)
            prev = reflection[i]
            if first or prev == 0j:
                numerator, denominator = (delta, total)
            else:
                numerator, denominator = (delta + total * prev, total + delta * prev)
            reflected = numerator / denominator * p
            if need_path:
                path[i] *= 2 * incident / denominator * p
            if near == receiver:
                returning[i] = reflected
            reflection[i] = reflected * p


@njit(cache=True, inline="always")
def _propagate(amplitude, q, distance):
    if amplitude == 0j:
        return 0j
    return decay(q, distance) * amplitude


@njit(cache=True, inline="always")
def _wave(
    sd,
    su,
    i,
    qr,
    node,
    state,
    down_distance,
    up_distance,
    above,
    plane,
    secondary_here,
    scattered,
    recovery,
    vertical_recovery,
):
    upper, lower = (state[TOP_REF, i], state[BOTTOM_REF, i])
    down, up = (sd + upper * su, su + lower * sd)
    if upper != 0j and lower != 0j:
        denominator = 1 - upper * lower
        if plane or not above or secondary_here:
            down /= denominator
        if plane or above or secondary_here:
            up /= denominator
    if plane:
        vd, vu = (upper * up, lower * down)
    elif above:
        wave = state[TOP_PATH, i] * up
        vd = _propagate(state[TOP_RETURN, i] * wave, qr, down_distance)
        vu = _propagate(lower * down if secondary_here else wave, qr, up_distance)
    else:
        wave = state[BOTTOM_PATH, i] * down
        vd = _propagate(upper * up if secondary_here else wave, qr, down_distance)
        vu = _propagate(state[BOTTOM_RETURN, i] * wave, qr, up_distance)
    scalar, difference = (vd + vu, vd - vu)
    if plane and (not scattered):
        scalar += (sd + su) * 0.5
        difference += (sd - su) * 0.5
    return (recovery * qr * difference, vertical_recovery * node * scalar, scalar)


@njit(cache=True)
def _recover(
    q,
    k,
    start,
    count,
    s,
    r,
    source_horizontal,
    source_symmetric,
    source_vertical,
    recovery,
    vertical_recovery,
    state,
    down_distance,
    up_distance,
    above,
    plane,
    scattered,
    tm,
    single_mode,
    out,
):
    h = complex(source_horizontal, 0.0)
    secondary_here = scattered and s == r
    for i in range(count):
        index = start + i
        node, qr = (k[index], q[r, i])
        sd, su = (h, -h)
        if source_symmetric != 0j:
            sd = source_symmetric / q[s, i]
            su = sd
        horizontal, vertical, scalar = (0j, 0j, 0j)
        if sd != 0j:
            horizontal, vertical, scalar = _wave(
                sd,
                su,
                i,
                qr,
                node,
                state,
                down_distance,
                up_distance,
                above,
                plane,
                secondary_here,
                scattered,
                recovery,
                vertical_recovery,
            )
        if source_vertical != 0j:
            sv = source_vertical / q[s, i] * node
            a, b, c = _wave(
                sv,
                sv,
                i,
                qr,
                node,
                state,
                down_distance,
                up_distance,
                above,
                plane,
                secondary_here,
                scattered,
                recovery,
                vertical_recovery,
            )
            horizontal, vertical, scalar = (horizontal + a, vertical + b, scalar + c)
        if tm:
            out[index, 0], out[index, 2], out[index, 4] = (horizontal, vertical, -scalar)
            if single_mode:
                out[index, 1], out[index, 3], out[index, 5] = (0j, 0j, 0j)
        else:
            out[index, 3], out[index, 5], out[index, 1] = (horizontal, vertical, scalar)
            if single_mode:
                out[index, 0], out[index, 2], out[index, 4] = (0j, 0j, 0j)


@njit(cache=True, nogil=True)
def evaluate_cartesian(
    omega, k, material, distances, layers, above, plane, source, magnetic, scattered
):
    s, r = layers
    nlayer = material.shape[1]
    nx, ny, nz = (source[3], source[4], source[5])
    tm_active = ny != 0 if magnetic else nx != 0 or nz != 0
    te_active = nx != 0 or nz != 0 if magnetic else ny != 0
    out = np.empty((len(omega), len(k), 6), np.complex128)
    if not (tm_active or te_active):
        out[:] = 0j
        return out
    width = min(len(k), 128)
    q = np.empty((nlayer, width), np.complex128)
    state = np.empty((6, width), np.complex128)
    upper, top_return, top_path = (state[TOP_REF], state[TOP_RETURN], state[TOP_PATH])
    lower, bottom_return, bottom_path = (
        state[BOTTOM_REF],
        state[BOTTOM_RETURN],
        state[BOTTOM_PATH],
    )
    top_span, bottom_span = (distances[0], distances[1])
    ratio = np.empty(nlayer, np.complex128)
    dispersion = np.empty(nlayer, np.complex128)
    admittance = np.empty(nlayer, np.complex128)
    k2 = k * k
    for fi, w in enumerate(omega):
        for j in range(nlayer):
            eh = complex(material[0, j], material[2, j] / w)
            dispersion[j] = eh * (w * w * material[4, j])
        for mode in range(2):
            tm = mode == 0
            if tm and (not tm_active) or (not tm and (not te_active)):
                continue
            for j in range(nlayer):
                if tm:
                    admittance[j] = complex(material[0, j], material[2, j] / w)
                    ratio[j] = admittance[j] / complex(material[1, j], material[3, j] / w)
                else:
                    admittance[j] = material[4, j]
                    ratio[j] = material[4, j] / material[5, j]
            transverse = tm != magnetic
            source_horizontal = 0.5 * nx if transverse else 0.0
            source_vertical = 0.5j * nz * ratio[s] if transverse else 0j
            source_symmetric = (
                0j if transverse else (-0.5j if tm else 0.5j) * w * admittance[s] * ny
            )
            recovery = -1j / (w * admittance[r])
            vert = (
                complex(material[1, r], material[3, r] / w) if tm else complex(material[5, r], 0.0)
            )
            vertical_recovery = 1 / (w * vert)
            for start in range(0, len(k), width):
                count = min(width, len(k) - start)
                for j in range(nlayer):
                    a, b = (ratio[j], dispersion[j])
                    for i in range(count):
                        q[j, i] = outgoing_root(a * k2[start + i] - b)
                _fold(q, admittance, top_span, 0, s, r, 1, count, upper, top_return, top_path)
                _fold(
                    q,
                    admittance,
                    bottom_span,
                    nlayer - 1,
                    s,
                    r,
                    -1,
                    count,
                    lower,
                    bottom_return,
                    bottom_path,
                )
                _recover(
                    q,
                    k,
                    start,
                    count,
                    s,
                    r,
                    source_horizontal,
                    source_symmetric,
                    source_vertical,
                    recovery,
                    vertical_recovery,
                    state,
                    distances[2, r],
                    distances[3, r],
                    above,
                    plane,
                    scattered,
                    tm,
                    not (tm_active and te_active),
                    out[fi],
                )
    return out


def spectrum(model, omega, k, z, secondary=False):
    omega = _vector(omega, "angular frequency")
    k = np.asarray(k, dtype=np.float64)
    if k.ndim not in (1, 2) or not k.size or (not np.isfinite(k).all()) or np.any(omega <= 0):
        raise ValueError("Expected positive angular frequencies and a finite 1-D or 2-D k grid")
    result = evaluate_cartesian(
        omega,
        np.ascontiguousarray(k.ravel()),
        *_geometry(model, float(z)),
        model.source,
        bool(model.kind),
        secondary,
    )
    return result.reshape((len(omega),) + k.shape + (6,))
