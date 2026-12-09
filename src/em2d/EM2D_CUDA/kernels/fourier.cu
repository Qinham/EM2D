constexpr double PI = 3.1415926535897932384626433832795;
struct C {
    double re, im;
    __device__ C(double r = 0, double i = 0) : re(r), im(i) {}
};
__device__ void add(C v, C &s, C &e) {
    double yr = v.re - e.re, tr = s.re + yr;
    e.re = (tr - s.re) - yr;
    s.re = tr;
    double yi = v.im - e.im, ti = s.im + yi;
    e.im = (ti - s.im) - yi;
    s.im = ti;
}
extern "C" __global__ void generate_quadrature(int nf, int intervals, int ng, const double *low2,
                                               const double *delta, const double *constants,
                                               double *nodes, double *weights) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, nk = intervals * ng;
    if (i >= nf * nk)
        return;
    int cell = i / ng, j = i % ng;
    double d = delta[cell];
    double k = __dsqrt_rn(__dadd_rn(low2[cell], __dmul_rn(d, constants[j])));
    double w = __dmul_rn(constants[3 * ng + j], d);
    w = __dmul_rn(w, constants[ng + j]);
    w = __dmul_rn(w, constants[2 * ng + j]);
    nodes[i] = k;
    weights[i] = __ddiv_rn(w, k);
}
template <int MASK, bool FAST = false, bool ZERO = false>
__device__ void space_body(int nf, int ns, int nk, int nr, int method, int varying,
                           double amplitude, const C *F, const double *nodes, const double *weights,
                           const double *x, const int *mapping, int vertical, C *out) {
    constexpr int NA = MASK == 63 ? 6 : 3;
    int row = blockIdx.x, fi = row / nr, ir = row % nr, t = threadIdx.x;
    if (fi >= nf)
        return;
    C sum[NA], err[NA];
    int sr = mapping[ir];
    for (int j = t; j < nk; j += blockDim.x) {
        int ki = varying ? (fi * ns + sr) * nk + j : sr * nk + j;
        double re, im, weight = 1;
        if (method == 0) {
            re = weights[3 * j + 2];
            im = x[ir] >= 0 ? weights[3 * j + 1] : -weights[3 * j + 1];
        } else {
            if (ZERO) {
                re = 1;
                im = 0;
            } else {
                double phase = nodes[ki] * x[ir];
                sincos(phase, &im, &re);
            }
            weight = weights[varying ? fi * nk + j : j];
        }
        for (int ac = 0; ac < NA; ++ac) {
            int c = MASK == 63 ? ac : 2 * ac + (MASK == 42 ? 1 : 0);
            C p = F[((fi * ns + sr) * nk + j) * 6 + c];
            bool odd = (c == 2 || c == 5) ^ bool(vertical);
            double factor = 2 * (odd ? im : re) * weight;
            if (FAST) {
                sum[ac].re = __fma_rn(odd ? -p.im : p.re, factor, sum[ac].re);
                sum[ac].im = __fma_rn(odd ? p.re : p.im, factor, sum[ac].im);
            } else
                add(odd ? C(-p.im * factor, p.re * factor) : C(p.re * factor, p.im * factor),
                    sum[ac], err[ac]);
        }
    }
    __shared__ C partial[4 * NA];
    for (int ac = 0; ac < NA; ++ac) {
        C s = sum[ac];
        for (int d = 16; d; d /= 2) {
            s.re += __shfl_down_sync(0xffffffff, s.re, d);
            s.im += __shfl_down_sync(0xffffffff, s.im, d);
        }
        if ((t & 31) == 0)
            partial[(t >> 5) * NA + ac] = s;
    }
    __syncthreads();
    if (t < 32) {
        C total[NA];
        for (int ac = 0; ac < NA; ++ac) {
            C s = t < 4 ? partial[t * NA + ac] : C();
            for (int d = 16; d; d /= 2) {
                s.re += __shfl_down_sync(0xffffffff, s.re, d);
                s.im += __shfl_down_sync(0xffffffff, s.im, d);
            }
            total[ac] = s;
        }
        if (t == 0) {
            double scale = amplitude / (2 * PI * (method == 0 ? fabs(x[ir]) : 1));
            for (int c = 0; c < 6; ++c)
                out[row * 6 + c] = C();
            for (int ac = 0; ac < NA; ++ac) {
                int c = MASK == 63 ? ac : 2 * ac + (MASK == 42 ? 1 : 0);
                out[row * 6 + c] = C(total[ac].re * scale, total[ac].im * scale);
            }
        }
    }
}
#define SPACE(NAME, MASK)                                                                          \
    extern "C" __global__ void NAME(int nf, int ns, int nk, int nr, int method, int varying,       \
                                    double amplitude, const C *F, const double *nodes,             \
                                    const double *weights, const double *x, const int *mapping,    \
                                    int vertical, C *out) {                                        \
        space_body<MASK>(nf, ns, nk, nr, method, varying, amplitude, F, nodes, weights, x,         \
                         mapping, vertical, out);                                                  \
    }
SPACE(space_tm, 21)
SPACE(space_te, 42)
SPACE(space_both, 63)
#define FAST_SPACE(NAME, MASK)                                                                     \
    extern "C" __global__ void NAME(int nf, int ns, int nk, int nr, int method, int varying,       \
                                    double amplitude, const C *F, const double *nodes,             \
                                    const double *weights, const double *x, const int *mapping,    \
                                    int vertical, C *out) {                                        \
        space_body<MASK, true>(nf, ns, nk, nr, method, varying, amplitude, F, nodes, weights, x,   \
                               mapping, vertical, out);                                            \
    }
FAST_SPACE(space_fast_tm, 21)
FAST_SPACE(space_fast_te, 42)
FAST_SPACE(space_fast_both, 63)
#define ZERO_SPACE(NAME, MASK)                                                                     \
    extern "C" __global__ void NAME(int nf, int ns, int nk, int nr, int method, int varying,       \
                                    double amplitude, const C *F, const double *nodes,             \
                                    const double *weights, const double *x, const int *mapping,    \
                                    int vertical, C *out) {                                        \
        space_body<MASK, false, true>(nf, ns, nk, nr, method, varying, amplitude, F, nodes,        \
                                      weights, x, mapping, vertical, out);                         \
    }
ZERO_SPACE(space_zero_tm, 21)
ZERO_SPACE(space_zero_te, 42)
ZERO_SPACE(space_zero_both, 63)
extern "C" __global__ void pack_integrands(int nf, int nk, int mask, const C *in,
                                           const double *weights, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nf * nk)
        return;
    int fi = i / nk, j = i % nk, na = mask == 63 ? 6 : 3;
    double w = 2 * weights[i];
    for (int ac = 0; ac < na; ++ac) {
        int c = na == 6 ? ac : 2 * ac + (mask == 42 ? 1 : 0);
        C p = in[i * 6 + c];
        out[(fi * na * 2 + 2 * ac) * nk + j] = p.re * w;
        out[(fi * na * 2 + 2 * ac + 1) * nk + j] = p.im * w;
    }
}
template <int MASK>
__device__ void warp_space_body(int nf, int nk, int nr, double amplitude, const double *in,
                                const double *nodes, const double *x, int vertical, C *out) {
    constexpr int NA = MASK == 63 ? 6 : 3;
    int row = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= nf * nr)
        return;
    int fi = row / nr, ir = row % nr;
    C sum[NA];
    for (int j = lane; j < nk; j += 32) {
        double sn, co;
        sincos(nodes[fi * nk + j] * x[ir], &sn, &co);
        for (int ac = 0; ac < NA; ++ac) {
            int c = MASK == 63 ? ac : 2 * ac + (MASK == 42 ? 1 : 0);
            bool odd = (c == 2 || c == 5) ^ bool(vertical);
            double re = in[(fi * NA * 2 + 2 * ac) * nk + j],
                   im = in[(fi * NA * 2 + 2 * ac + 1) * nk + j], ph = odd ? sn : co;
            sum[ac].re = __fma_rn(odd ? -im : re, ph, sum[ac].re);
            sum[ac].im = __fma_rn(odd ? re : im, ph, sum[ac].im);
        }
    }
    for (int ac = 0; ac < NA; ++ac) {
        for (int d = 16; d; d /= 2) {
            sum[ac].re += __shfl_down_sync(0xffffffff, sum[ac].re, d);
            sum[ac].im += __shfl_down_sync(0xffffffff, sum[ac].im, d);
        }
    }
    if (lane == 0) {
        double scale = amplitude / (2 * PI);
        for (int c = 0; c < 6; ++c)
            out[row * 6 + c] = C();
        for (int ac = 0; ac < NA; ++ac) {
            int c = MASK == 63 ? ac : 2 * ac + (MASK == 42 ? 1 : 0);
            out[row * 6 + c] = C(sum[ac].re * scale, sum[ac].im * scale);
        }
    }
}
#define WARP_SPACE(NAME, MASK)                                                                     \
    extern "C" __global__ void NAME(int nf, int nk, int nr, double amplitude, const double *in,    \
                                    const double *nodes, const double *x, int vertical, C *out) {  \
        warp_space_body<MASK>(nf, nk, nr, amplitude, in, nodes, x, vertical, out);                 \
    }
WARP_SPACE(space_warp_tm, 21)
WARP_SPACE(space_warp_te, 42)
WARP_SPACE(space_warp_both, 63)

template <int MASK>
__device__ void ragged_body(int nf, int ntotal, int nr, double amplitude, const C *F,
                            const double *nodes, const double *filter, const double *quad,
                            const double *x, const int *start, const int *count, const int *method,
                            int vertical, C *out) {
    constexpr int NA = MASK == 63 ? 6 : 3;
    int row = blockIdx.x, fi = row / nr, ir = row % nr, t = threadIdx.x;
    if (fi >= nf)
        return;
    C sum[NA], err[NA];
    int lo = start[ir], n = count[ir], type = method[ir];
    for (int j = t; j < n; j += blockDim.x) {
        double re, im, w = 1;
        if (type == 0) {
            re = filter[3 * j + 2];
            im = x[ir] >= 0 ? filter[3 * j + 1] : -filter[3 * j + 1];
        } else {
            sincos(nodes[lo + j] * x[ir], &im, &re);
            w = quad[j];
        }
        for (int ac = 0; ac < NA; ++ac) {
            int c = MASK == 63 ? ac : 2 * ac + (MASK == 42 ? 1 : 0);
            C p = F[((fi * ntotal + lo + j) * 6) + c];
            bool odd = (c == 2 || c == 5) ^ bool(vertical);
            double factor = 2 * (odd ? im : re) * w;
            add(odd ? C(-p.im * factor, p.re * factor) : C(p.re * factor, p.im * factor), sum[ac],
                err[ac]);
        }
    }
    __shared__ C partial[4 * NA];
    for (int ac = 0; ac < NA; ++ac) {
        C s = sum[ac];
        for (int d = 16; d; d /= 2) {
            s.re += __shfl_down_sync(0xffffffff, s.re, d);
            s.im += __shfl_down_sync(0xffffffff, s.im, d);
        }
        if ((t & 31) == 0)
            partial[(t >> 5) * NA + ac] = s;
    }
    __syncthreads();
    if (t < 32) {
        C total[NA];
        for (int ac = 0; ac < NA; ++ac) {
            C s = t < 4 ? partial[t * NA + ac] : C();
            for (int d = 16; d; d /= 2) {
                s.re += __shfl_down_sync(0xffffffff, s.re, d);
                s.im += __shfl_down_sync(0xffffffff, s.im, d);
            }
            total[ac] = s;
        }
        if (t == 0) {
            double scale = amplitude / (2 * PI * (type == 0 ? fabs(x[ir]) : 1));
            for (int c = 0; c < 6; ++c)
                out[row * 6 + c] = C();
            for (int ac = 0; ac < NA; ++ac) {
                int c = MASK == 63 ? ac : 2 * ac + (MASK == 42 ? 1 : 0);
                out[row * 6 + c] = C(total[ac].re * scale, total[ac].im * scale);
            }
        }
    }
}
#define RAGGED(NAME, MASK)                                                                         \
    extern "C" __global__ void NAME(int nf, int ntotal, int nr, double amplitude, const C *F,      \
                                    const double *nodes, const double *filter, const double *quad, \
                                    const double *x, const int *start, const int *count,           \
                                    const int *method, int vertical, C *out) {                     \
        ragged_body<MASK>(nf, ntotal, nr, amplitude, F, nodes, filter, quad, x, start, count,      \
                          method, vertical, out);                                                  \
    }
RAGGED(space_ragged_tm, 21)
RAGGED(space_ragged_te, 42)
RAGGED(space_ragged_both, 63)
extern "C" __global__ void expand_frequency(int nm, int nf, int nr, int nc, const int *map,
                                            const double *signs, const C *in, C *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nm * nf * nr * 6)
        return;
    int c = i % 6, r = i / 6 % nr, f = i / (6 * nr) % nf, m = i / (6 * nr * nf);
    C v = in[((m * nf + f) * nc + map[r]) * 6 + c];
    double s = signs[(m * nr + r) * 6 + c];
    out[i] = C(v.re * s, v.im * s);
}
extern "C" __global__ void pad_half(int ns, int nm, int nf, int nr, int start, const double *omega,
                                    const C *F, double fc, double t0, int mask, C *half) {
    int nh = ns / 2 + 1, na = mask == 63 ? 6 : 3, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nh * nm * nr * na)
        return;
    int bin = i % nh, ac = i / nh % na, c = na == 6 ? ac : 2 * ac + (mask == 42 ? 1 : 0);
    int r = i / (nh * na) % nr, m = i / (nh * na * nr), fi = bin - start;
    C v;
    if (fi >= 0 && fi < nf) {
        v = F[((m * nf + fi) * nr + r) * 6 + c];
        if (fc > 0) {
            double w = omega[fi], q = w * w / (4 * PI * PI * fc * fc);
            double a = 2 * sqrt(PI) / (PI * fc) * q * exp(-q), s, co;
            sincos(w * t0, &s, &co);
            v = C(v.re * co - v.im * s, v.re * s + v.im * co);
            v.re *= a;
            v.im *= a;
        }
        v.im = (bin == 0 || (ns % 2 == 0 && bin == ns / 2)) ? 0 : -v.im;
    }
    half[i] = v;
}

extern "C" __global__ void time_from_real(int ns, int nt, int nm, int nr, int nc, double df,
                                          int mask, int folded, const int *map, const double *signs,
                                          const double *signal, double *out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= nt * nm * nr * 6)
        return;
    int c = i % 6, r = i / 6 % nr, m = i / (6 * nr) % nm, t = i / (6 * nr * nm),
        na = mask == 63 ? 6 : 3;
    int canonical = folded ? map[r] : r;
    double scale = df * (folded ? signs[(m * nr + r) * 6 + c] : 1.0);
    out[i] = (mask & (1 << c))
                 ? signal[((m * nc + canonical) * na + (na == 6 ? c : c / 2)) * ns + t] * scale
                 : 0;
}
