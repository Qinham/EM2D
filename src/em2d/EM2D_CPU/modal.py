import math

import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def outgoing_root(z):
    x, y = (z.real, z.imag)
    if y == 0.0:
        if x < 0.0:
            return complex(0.0, -math.sqrt(-x))
        return complex(math.sqrt(x), 0.0)
    scale = max(abs(x), abs(y))
    radius = math.sqrt(x * x + y * y) if 1e-150 < scale < 1e150 else math.hypot(x, y)
    t = math.sqrt(0.5 * radius + 0.5 * abs(x))
    if x >= 0:
        return complex(t, y / (2 * t))
    return complex(abs(y) / (2 * t), math.copysign(t, y))


@njit(cache=True, inline="always")
def decay(q, distance):
    if math.isinf(distance):
        return 0j
    if distance == 0:
        return 1 + 0j
    amp = math.exp(-q.real * distance)
    if amp == 0.0 or q.imag == 0.0:
        return complex(amp, 0)
    angle = -q.imag * distance
    return complex(amp * math.cos(angle), amp * math.sin(angle))


@njit(cache=True)
def stack(q, admittance, distance, far, source, receiver, step):
    reflection, receiver_return, transmission = (0j, 0j, 1 + 0j)
    for near in range(far + step, source + step, step):
        adjacent = near - step
        incident = q[near] * admittance[adjacent]
        other = q[adjacent] * admittance[near]
        total, delta = (incident + other, incident - other)
        denominator = total + delta * reflection
        prop = decay(q[near], distance[near])
        reflected = (delta + total * reflection) / denominator * prop
        if near == receiver:
            receiver_return = reflected
        if (near - receiver) * step > 0:
            transmission *= 2 * incident / denominator * prop
        reflection = reflected * prop
    return (reflection, receiver_return, transmission)


@njit(cache=True)
def modal_fields(
    k,
    q,
    coeff,
    distances,
    layers,
    source_factor,
    antisymmetric,
    vertical,
    recovery,
    vertical_recovery,
    above,
    plane,
    scattered,
):
    s, r = layers
    for j in range(len(q)):
        q[j] = outgoing_root(coeff[0, j] * (k * k) - coeff[1, j])
    upper, up_return, up_path = stack(q, coeff[2], distances[0], 0, s, r, 1)
    lower, down_return, down_path = stack(q, coeff[2], distances[1], len(q) - 1, s, r, -1)
    sd = source_factor if antisymmetric else source_factor / q[s]
    if vertical:
        sd *= k
    su = -sd if antisymmetric else sd
    denominator = 1 - upper * lower
    down = (sd + upper * su) / denominator
    up = (su + lower * sd) / denominator
    if plane:
        vd, vu = (upper * up, lower * down)
    elif above:
        path = up_path * up
        vd = decay(q[r], distances[2, r]) * (up_return * path)
        vu = decay(q[r], distances[3, r]) * (lower * down if scattered and s == r else path)
    else:
        path = down_path * down
        vd = decay(q[r], distances[2, r]) * (upper * up if scattered and s == r else path)
        vu = decay(q[r], distances[3, r]) * (down_return * path)
    scalar, difference = (vd + vu, vd - vu)
    if plane and (not scattered):
        if plane == 1:
            scalar += (sd + su) * 0.5
            difference += (sd - su) * 0.5
        elif plane == 2:
            scalar += sd
            difference += sd
        else:
            scalar += su
            difference -= su
    return (recovery * q[r] * difference, vertical_recovery * k * scalar, scalar)


@njit(cache=True, inline="always")
def compensated(total, carry, value):
    adjusted = value - carry
    updated = total + adjusted
    return (updated, updated - total - adjusted)


@njit(cache=True, nogil=True)
def evaluate(
    omega,
    nodes,
    even,
    odd,
    material,
    distances,
    layers,
    above,
    plane,
    tm,
    magnetic,
    vertical,
    direction,
    scattered,
    integrate,
):
    nlayer = material.shape[1]
    nf, (nr, nk) = (len(omega), nodes.shape)
    result = np.empty((nf, nr, 1 if integrate else nk, 3), np.complex128)
    coeff = np.empty((3, nlayer), np.complex128)
    q = np.empty(nlayer, np.complex128)
    s, r = layers
    for fi in range(nf):
        w = omega[fi]
        for j in range(nlayer):
            eh = complex(material[0, j], material[2, j] / w)
            ev = complex(material[1, j], material[3, j] / w)
            coeff[0, j] = eh / ev if tm else material[4, j] / material[5, j]
            coeff[1, j] = eh * (w * w * material[4, j])
            coeff[2, j] = eh if tm else material[4, j]
        antisymmetric = tm != magnetic and (not vertical)
        if vertical:
            source_factor = 0.5j * direction * coeff[0, s]
        elif antisymmetric:
            source_factor = complex(0.5 * direction, 0)
        else:
            source_factor = (-(0.5j * w) if tm else 0.5j * w) * coeff[2, s] * direction
        recovery = -1j / (w * coeff[2, r])
        vert = complex(material[1, r], material[3, r] / w) if tm else complex(material[5, r], 0)
        vertical_recovery = 1 / (w * vert)
        for ri in range(nr):
            v0, v1, v2 = (0j, 0j, 0j)
            c0, c1, c2 = (0j, 0j, 0j)
            for j in range(nk):
                a, b, c = modal_fields(
                    nodes[ri, j],
                    q,
                    coeff,
                    distances,
                    layers,
                    source_factor,
                    antisymmetric,
                    vertical,
                    recovery,
                    vertical_recovery,
                    above,
                    plane,
                    scattered,
                )
                if tm:
                    c = -c
                if integrate:
                    same = odd[ri, j] if vertical else even[ri, j]
                    opposite = even[ri, j] if vertical else odd[ri, j]
                    v0, c0 = compensated(v0, c0, a * same)
                    v1, c1 = compensated(v1, c1, b * opposite)
                    v2, c2 = compensated(v2, c2, c * same)
                else:
                    result[fi, ri, j, 0] = a
                    result[fi, ri, j, 1] = b
                    result[fi, ri, j, 2] = c
            if integrate:
                result[fi, ri, 0, 0] = v0
                result[fi, ri, 0, 1] = v1
                result[fi, ri, 0, 2] = v2
    return result
