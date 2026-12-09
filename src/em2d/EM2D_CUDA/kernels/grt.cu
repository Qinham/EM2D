struct C {
    double re, im;
    __device__ C(double r = 0.0, double i = 0.0) : re(r), im(i) {}
};
__device__ inline C operator+(C a, C b) {
    return C(a.re + b.re, a.im + b.im);
}
__device__ inline C operator-(C a, C b) {
    return C(a.re - b.re, a.im - b.im);
}
__device__ inline C operator-(C a) {
    return C(-a.re, -a.im);
}
__device__ inline C operator*(C a, C b) {
    return C(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re);
}
__device__ inline C operator*(C a, double b) {
    return C(a.re * b, a.im * b);
}
__device__ inline C operator*(double a, C b) {
    return b * a;
}
__device__ inline C operator/(C a, double b) {
    if (fabs(b) > 1e-150 && fabs(b) < 1e150) {
        double r = 1.0 / b;
        return C(a.re * r, a.im * r);
    }
    return C(a.re / b, a.im / b);
}
__device__ inline C operator/(C a, C b) {

    double scale = fmax(fabs(b.re), fabs(b.im));
    double ascale = fmax(fabs(a.re), fabs(a.im));
    if (scale > 1e-150 && scale < 1e150 && ascale < 1e150 && (ascale > 1e-150 || ascale == 0.0)) {
        double reciprocal = 1.0 / (b.re * b.re + b.im * b.im);
        return C((a.re * b.re + a.im * b.im) * reciprocal,
                 (a.im * b.re - a.re * b.im) * reciprocal);
    }

    if (fabs(b.re) >= fabs(b.im)) {
        double r = b.im / b.re, d = b.re + b.im * r;
        return C((a.re + a.im * r) / d, (a.im - a.re * r) / d);
    }
    double r = b.re / b.im, d = b.im + b.re * r;
    return C((a.re * r + a.im) / d, (a.im * r - a.re) / d);
}
__device__ inline C root(C z) {
    if (z.re == 0.0 && z.im == 0.0)
        return C();
    if (z.im == 0.0)
        return z.re >= 0 ? C(sqrt(z.re)) : C(0, -sqrt(-z.re));
    double scale = fmax(fabs(z.re), fabs(z.im));
    double norm =
        (scale > 1e-150 && scale < 1e150) ? sqrt(z.re * z.re + z.im * z.im) : hypot(z.re, z.im);
    double t = sqrt(0.5 * (norm + fabs(z.re)));
    if (z.re >= 0.0)
        return C(t, z.im / (2 * t));
    return C(fabs(z.im) / (2 * t), copysign(t, z.im == 0.0 ? -0.0 : z.im));
}
__device__ inline C phase(double theta) {
    if (theta == 0.0)
        return C(1);
    double s, c;
    sincos(theta, &s, &c);
    return C(c, s);
}
__device__ inline C decay(C q, double d) {
    if (isinf(d))
        return C();
    if (d == 0.0)
        return C(1);
    double amp = q.re == 0.0 ? 1.0 : exp(-q.re * d);
    if (amp == 0.0)
        return C();
    return q.im == 0.0 ? C(amp) : phase(-q.im * d) * amp;
}

__device__ __forceinline__ double source_x(const double *src) {
#if defined(SOURCE_HAS_X) && SOURCE_HAS_X == 0
    return 0.0;
#else
    return src[3];
#endif
}

__device__ __forceinline__ double source_y(const double *src) {
#if defined(SOURCE_HAS_Y) && SOURCE_HAS_Y == 0
    return 0.0;
#else
    return src[4];
#endif
}

__device__ __forceinline__ double source_z(const double *src) {
#if defined(SOURCE_HAS_Z) && SOURCE_HAS_Z == 0
    return 0.0;
#else
    return src[5];
#endif
}

constexpr int NC = 11;
__device__ __forceinline__ void layer_coefficients(int j, int L, double w, const double *mat,
                                                   C *p) {
    p[0] = C(mat[j], mat[2 * L + j] / w);
    p[1] = C(mat[L + j], mat[3 * L + j] / w);
    p[2] = p[0] / p[1];
    p[3] = C(mat[4 * L + j] / mat[5 * L + j]);
    p[4] = p[0] * (w * w * mat[4 * L + j]);
    p[5] = p[0] * (-w * w);
    p[6] = C(0, -w * mat[4 * L + j]);
    p[7] = (p[5].re == 0.0 && p[5].im == 0.0) ? C() : C(.5) / p[5];
    p[8] = C(.5) / p[6];
    p[9] = C(0, -1.0 / w) / p[1];
    p[10] = C(1.0 / (w * mat[5 * L + j]));
}
extern "C" __global__ void prepare_layers(int L, int nf, const double *mat, const double *omega,
                                          C *coeff) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < L * nf)
        layer_coefficients(i % L, L, omega[i / L], mat, coeff + i * NC);
}
struct RT {
    C g, P, gr;
    __device__ __forceinline__ RT() : g(), P(1), gr() {}
};

struct LacDen {
    C den;
    double inverse;
    bool ordinary;
    __device__ __forceinline__ LacDen(C b) : den(b) {
        double scale = fmax(fabs(b.re), fabs(b.im));
        ordinary = scale > 1e-150 && scale < 1e150;
        inverse = ordinary ? 1.0 / (b.re * b.re + b.im * b.im) : 0.;
    }
    __device__ __forceinline__ C apply(C a) const {
        double scale = fmax(fabs(a.re), fabs(a.im));
        if (ordinary && scale < 1e150 && (scale > 1e-150 || scale == 0.))
            return C((a.re * den.re + a.im * den.im) * inverse,
                     (a.im * den.re - a.re * den.im) * inverse);
        return a / den;
    }
};

template <bool TM> __device__ __forceinline__ C normalized_q(int j, double k, const C *coeff) {
    const C *p = coeff + j * NC;
    return TM ? root(p[2] * (k * k) - p[4]) : root(p[3] * (k * k) - p[4]);
}
template <bool TM> __device__ __forceinline__ C normalized_ad(int j, const C *coeff) {
    return TM ? coeff[j * NC] : C(coeff[j * NC + 6].im);
}
template <bool TM>
__device__ __forceinline__ C normalized_cached_q(int j, int s, int r, double k, const C *coeff,
                                                 C qs, C qr) {
    return j == s ? qs : (j == r ? qr : normalized_q<TM>(j, k, coeff));
}
__device__ __forceinline__ void normalized_boundary(C qc, C qn, C ac, C an, C returning,
                                                    bool upward, bool need_transmission, C &u,
                                                    C &v) {
    C cross1 = an * qc, cross2 = ac * qn, total = cross1 + cross2;
    C delta = upward ? cross2 - cross1 : cross1 - cross2;
    LacDen den(total + delta * returning);
    v = den.apply(delta + total * returning);
    if (need_transmission)
        u = den.apply((upward ? cross2 : cross1) * 2.);
}

template <bool TM, int KIND>
__device__ __forceinline__ void
normalized_mode(double k, double w, double zr, int r, int L, int s, const double *mat,
                const C *coeff, const double *src, const double *thick, const double *sg, double dd,
                double du, bool secondary, C *out) {
    L = MAX_LAYERS;
#ifdef SOURCE_LAYER
    s = SOURCE_LAYER;
#endif
#ifdef RECEIVER_LAYER
    r = RECEIVER_LAYER;
#endif
    C qs = normalized_q<TM>(s, k, coeff), qr = r == s ? qs : normalized_q<TM>(r, k, coeff);
    C source_up = s == 0 ? C() : decay(qs, sg[0]);
    C source_down = s == L - 1 ? C() : decay(qs, sg[1]);
    bool plane = r == s && zr == src[1];
#ifdef RECEIVER_COPLANAR
    plane = RECEIVER_COPLANAR;
#endif

    if (!TM && KIND == 0 && r == s && !plane && source_up.re == 0 && source_up.im == 0 &&
        source_down.re == 0 && source_down.im == 0) {
        C direct = decay(qs, fabs(zr - src[1]));
        if (direct.re == 0 && direct.im == 0) {
            C a = C(0, -source_y(src) * .5) / qs;
            if (isfinite(a.re) && isfinite(a.im) && isfinite(coeff[s * NC + 6].im) &&
                isfinite(k * coeff[r * NC + 10].re))
                return;
        }
    }
    RT top, bottom;
    C qc = normalized_cached_q<TM>(0, s, r, k, coeff, qs, qr), ac = normalized_ad<TM>(0, coeff),
      current_down;
    for (int j = 0; j < s; ++j) {
        C qn = normalized_cached_q<TM>(j + 1, s, r, k, coeff, qs, qr),
          an = normalized_ad<TM>(j + 1, coeff);
        C up = j + 1 == s ? source_up : decay(qn, thick[j + 1]), u, v;
        normalized_boundary(qc, qn, ac, an, current_down * top.g, true, r < s && j + 1 > r, u, v);
        top.g = v * up;
        if (r < s && j + 1 == r)
            top.gr = top.g;
        if (r < s && j + 1 > r)
            top.P = top.P * (u * up);
        current_down = up;
        qc = qn;
        ac = an;
    }
    C qn = normalized_cached_q<TM>(L - 1, s, r, k, coeff, qs, qr),
      an = normalized_ad<TM>(L - 1, coeff), next_up;
    for (int j = L - 2; j >= s; --j) {
        qc = normalized_cached_q<TM>(j, s, r, k, coeff, qs, qr);
        ac = normalized_ad<TM>(j, coeff);
        C down = j == s ? source_down : decay(qc, thick[j]), u, v;
        normalized_boundary(qc, qn, ac, an, next_up * bottom.g, false, r > s && j < r, u, v);
        bottom.g = v * down;
        if (r > s && j == r)
            bottom.gr = bottom.g;
        if (r > s && j < r)
            bottom.P = bottom.P * (u * down);
        next_up = down;
        qn = qc;
        an = ac;
    }
    C upper = source_up * top.g, lower = source_down * bottom.g;
    C returning = r == s ? (zr < src[1] ? top.g : bottom.g) : (r < s ? top.gr : bottom.gr);
    C path = r < s ? top.P : (r > s ? bottom.P : C(1));
    const C *sc = coeff + s * NC;
    const C *rc = coeff + r * NC;
    C sd, su;
    if (TM) {
        if (KIND == 0) {
            C horizontal(source_x(src) * .5), vertical;
            if (source_z(src) != 0)
                vertical = (sc[2] * C(0, k * source_z(src) * .5)) / qs;
            sd = horizontal + vertical;
            su = -horizontal + vertical;
        } else {
            sd = (sc[0] * C(0, -w * source_y(src) * .5)) / qs;
            su = sd;
        }
    } else {
        if (KIND == 0) {
            sd = (-sc[6] * (source_y(src) * .5)) / qs;
            su = sd;
        } else {
            C horizontal(source_x(src) * .5), vertical;
            if (source_z(src) != 0)
                vertical = C(0, sc[3].re * k * source_z(src) * .5) / qs;
            sd = horizontal + vertical;
            su = -horizontal + vertical;
        }
    }
    C denominator = (s == 0 || s == L - 1) ? C(1) : C(1) - upper * lower;
    LacDen source_den(denominator);
    C down_amplitude, up_amplitude;
#if defined(SOURCE_HAS_X) && defined(SOURCE_HAS_Z)
    constexpr bool pure = (TM ? KIND == 1 : KIND == 0) || !SOURCE_HAS_X || !SOURCE_HAS_Z;
    constexpr bool antisymmetric = (TM ? KIND == 0 : KIND == 1) && SOURCE_HAS_X && !SOURCE_HAS_Z;
#else
    bool pure = (TM ? KIND == 1 : KIND == 0) || source_x(src) == 0 || source_z(src) == 0;
    bool antisymmetric = (TM ? KIND == 0 : KIND == 1) && source_x(src) != 0 && source_z(src) == 0;
#endif
    if (pure) {
        C amplitude = source_den.apply(sd);
        if (antisymmetric) {
            down_amplitude = amplitude * (C(1) - upper);
            up_amplitude = -amplitude * (C(1) - lower);
        } else {
            down_amplitude = amplitude * (C(1) + upper);
            up_amplitude = amplitude * (C(1) + lower);
        }
    } else {
        down_amplitude = source_den.apply(sd + upper * su);
        up_amplitude = source_den.apply(su + lower * sd);
    }
    C vd, vu;
    if (plane) {
        vd = upper * up_amplitude;
        vu = lower * down_amplitude;
    } else {
        C down = decay(qr, dd), up = decay(qr, du);
        if (zr < src[1]) {
            C at = path * up_amplitude;
            vu = up * at;
            vd = down * (returning * at);
        } else {
            C at = path * down_amplitude;
            vd = down * at;
            vu = up * (returning * at);
        }
        if (secondary && r == s) {
            if (zr < src[1])
                vu = up * (lower * down_amplitude);
            else
                vd = down * (upper * up_amplitude);
        }
    }
    C scalar = vd + vu, difference = vd - vu;
    if (plane && !secondary) {
        scalar = scalar + (sd + su) * .5;
        difference = difference + (sd - su) * .5;
    }
    if (TM) {
        out[4] = -scalar;
        out[0] = (rc[7] * C(0, 2 * w) * qr) * difference;
        out[2] = C(-rc[9].im, rc[9].re) * (k)*scalar;
    } else {
        out[1] = scalar;
        out[3] = (rc[8] * (-2.) * qr) * difference;
        out[5] = scalar * (k * rc[10].re);
    }
}

template <int MODE, int KIND>
__device__ __forceinline__ void lac_grt_v7(double k, double w, double zr, int r, int L, int s,
                                           const double *mat, const C *coeff, const double *src,
                                           const double *thick, const double *sg, double dd,
                                           double du, bool secondary, C *out) {
    for (int c = 0; c < 6; ++c)
        out[c] = C();
    if (MODE & 1)
        normalized_mode<true, KIND>(k, w, zr, r, L, s, mat, coeff, src, thick, sg, dd, du,
                                    secondary, out);
    if (MODE & 2)
        normalized_mode<false, KIND>(k, w, zr, r, L, s, mat, coeff, src, thick, sg, dd, du,
                                     secondary, out);
}

extern "C" __global__ void grt_spectrum(int L, int s, int nf, int ns, int nk, int varying,
                                        const double *mat, const C *coef, const double *src,
                                        const double *thick, const double *sg, const double *k,
                                        const double *omega, double zr, int r, double dd, double du,
                                        int secondary, C *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf * ns * nk)
        return;
    int fi = i / (ns * nk);
    C p[6];
    lac_grt_v7<SOURCE_MODE, SOURCE_KIND>(k[varying ? i : i % (ns * nk)], omega[fi], zr, r, L, s,
                                         mat, coef + fi * L * NC, src, thick, sg, dd, du,
                                         secondary != 0, p);
    for (int c = 0; c < 6; ++c)
        out[i * 6 + c] = p[c];
}
