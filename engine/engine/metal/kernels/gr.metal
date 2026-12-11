// metal/kernels/gr.metal - the hyper-connection (gated residual) read for a window of tokens, with the previous
// sublayer's write folded in.  The math is fused_gr.hpp's (native contract: FP32 activations, BF16 weights):
//
//   gr_norm  R'[c] = R[c] + bo * 2 sigmoid(inj_prev[c] / hc)       (when apply; written back in place)
//            xn[c] = R'[c] * w_norm[c] * rsqrt(mean(R'[c]^2) + eps)
//   gr_down  lo[k] = silu((w_down[k] . xn) / hc)   k < hc_lr;   inject[c] = w_inject[c] . xn
//   gr_up    mixed[d] = mean_c xn[c][d] * sigmoid(w_up[c n + d] . lo), written as prepared activations (xprep's
//            planes and per-16 sums) for the GEMVs that read it
//
// Shapes: n_embd 2560, hc 4, hc_lr 320.  Per token t: R[t] (hc * n), bo[t] (n), inj_prev[t] (hc), xn[t] (hc * n),
// lo[t] (hc_lr), inject[t] (hc), XP planes of n_tok rows.

constant int GR_NTOK [[function_constant(1)]];
// GEO_NJ: n_embd / 256, the elements per thread of one stream's row in gr_norm2 (Flash-Next 10); GEO_GRU_NU: the units of one up row a lane of
// the prefetching gr_up holds, ceil(hc_lr / 32 / 4) (Flash-Next 3).  The host prelude (engine/geo.h) defines them for another shape.
#ifdef GEO_NJ
#define GR_NJ GEO_NJ
#else
#define GR_NJ 10
#endif
#ifdef GEO_GRU_NU
#define GR_NU GEO_GRU_NU
#else
#define GR_NU 3
#endif

struct GrArgs {
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint n_tok;
    uint apply;
    float eps;
};

// one threadgroup per (stream c, token t), 256 threads
kernel void gr_norm(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                    device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                    device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    float ss = 0.0f;
    for (uint d = tid; d < n; d += 256) {
        float v = r[d];
        if (a.apply) {
            v = fma(bo[t * n + d], g, v);
            r[d] = v;
        }
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    device const float* w = w_norm + c * n;
    for (uint d = tid; d < n; d += 256) o[d] = r[d] * w[d] * rs;
}

// gr_norm with its loads batched: the same arithmetic, in the same order, as gr_norm (n_embd 2560: ten elements a thread).  gr_norm's
// loop stores R in place between the loads of the next elements, which the compiler cannot move past each other, so its ten
// iterations were ten dependent memory latencies (plus ten more in the second loop); here R, bo and w_norm are all loaded
// first, then summed, reduced and stored.
kernel void gr_norm2(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                     device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                     device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NJ = GR_NJ;
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    device const float* b = bo + t * n;
    device const float* w = w_norm + c * n;
    float rv[NJ], wv[NJ], bv[NJ];
    for (int j = 0; j < NJ; ++j) rv[j] = r[tid + 256 * j];
    if (a.apply)
        for (int j = 0; j < NJ; ++j) bv[j] = b[tid + 256 * j];
    for (int j = 0; j < NJ; ++j) wv[j] = w[tid + 256 * j];
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    float ss = 0.0f;
    for (int j = 0; j < NJ; ++j) {
        float v = rv[j];
        if (a.apply) {
            v = fma(bv[j], g, v);
            rv[j] = v;
        }
        ss = fma(v, v, ss);
    }
    if (a.apply)
        for (int j = 0; j < NJ; ++j) r[tid + 256 * j] = rv[j];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    for (int j = 0; j < NJ; ++j) o[tid + 256 * j] = rv[j] * wv[j] * rs;
}

// rows: 0 .. hc_lr - 1 = w_down, hc_lr .. hc_lr + hc - 1 = w_inject (both bf16 rows of hc * n_embd).
// SG simdgroups split the row's units KS ways; LPR = 32 (a simdgroup per row); RS = SG / KS rows per threadgroup.
// one row's K-split partial over xn (units of format F)
template <int F>
static inline void grd_acc(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                           thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// the same sums with the loads of two units in flight (units u and u + 32 decoded before either is combined): the lane order and the
// per-token addition order are grd_acc's (A then B), so every bit is the same; only the memory latencies overlap.  A lane has 1-2 units here.
template <int F>
static inline void grd_acc_p(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                             thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    int u = u0 + lane;
    for (; u + 32 < u1; u += 64) {
        float qa[UNIT], qb[UNIT];
        float4 sa, sb;
        Dec<F>::run(w, u, qa, sa, notab);
        Dec<F>::run(w, u + 32, qb, sb, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xa[UNIT], xb[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xa + k);
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * (u + 32) + k, xb + k);
            acc[t] += unit_combine<UNIT>(qa, sa, xa, xsum);
            acc[t] += unit_combine<UNIT>(qb, sb, xb, xsum);
        }
    }
    for (; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// FI: the inject rows' format (the Unsloth files: Q8_0 down, F32 inject); FI = F is the original kernel
template <int SG, int KS, int F, int FI, int PF = 0>
kernel void gr_down_f(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                    device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                    device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    threadgroup float red[KS * RS * 8];
    threadgroup uint notab[1];
    const int ks = sg / RS, rs = sg % RS;
    const int row = int(tg.x) * RS + rs;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        if (rr < int(a.hc_lr)) grd_acc_p<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc_p<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    } else {
        if (rr < int(a.hc_lr)) grd_acc<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0) red[(ks * RS + rs) * 8 + t] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && lane < GR_NTOK && row < nrows) {
        const int t = lane;
        float v = 0.0f;
        for (int k = 0; k < KS; ++k) v += red[(k * RS + rs) * 8 + t];
        if (row < int(a.hc_lr)) {
            const float z = v / float(a.hc);
            lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
        } else {
            inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
        }
    }
}

// A threadgroup owns 16 consecutive d for all hc = 4 streams: 8 simdgroups, simdgroup s -> stream s / 2 and
// d0 + 8 (s % 2) .. + 8; LPR = 4 lanes per row (320 = 20 units of 16, 5 per lane).
// XP: [4 kinds][n_tok][n] then S16 [n_tok][n / 16] (units.metal's xprep layout).
template <int F, int PF = 0>
kernel void gr_up_f(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                  device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                  constant GrArgs& a [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(tg.x) * 16 + dl;
    constexpr int UNIT = fmt<F>::UNIT;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / fmt<F>::QK * fmt<F>::BB);
    const int U = int(a.hc_lr) / UNIT;
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        // up to three units (U = 10 over 4 lanes) decoded before the first is combined; the per-token order is u = li, li + 4, li + 8
        constexpr int NU = GR_NU;
        float q[NU][UNIT];
        float4 sc[NU];
        for (int j = 0; j < NU; ++j)
            if (li + 4 * j < U) Dec<F>::run(w, li + 4 * j, q[j], sc[j], notab);
        for (int t = 0; t < GR_NTOK; ++t)
            for (int j = 0; j < NU; ++j)
                if (li + 4 * j < U) {
                    float xs[UNIT], xsum[2] = {0.0f, 0.0f};
                    for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * (li + 4 * j) + k, xs + k);
                    acc[t] += unit_combine<UNIT>(q[j], sc[j], xs, xsum);
                }
    } else
    for (int u = li; u < U; u += 4) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 16 threads per token: thread j -> d0 + j
    const int t = tid / 16, j = tid & 15;
    if (t < GR_NTOK) {
        const int dd = int(tg.x) * 16 + j;
        const int hc = int(a.hc);
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m = m / float(hc);
        const uint plane = a.n_tok * uint(n);
        device float* raw = xp + t * n + dd;
        raw[0] = m;
        if (!xraw) {
            const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                                  0.00006103515625f};
            const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
            raw[plane] = m * q2s[j & 7];
            raw[2 * plane] = m * p4s[j & 3];
            raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        }
        if (xh16 && !xrot) put_x16(xp, plane, t * n + dd, j, m);
        if (!xraw) msum[t][j] = m;
    }
    if (!xraw) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < GR_NTOK && j == 0) {
            // the per-16 sum in xprep's order (even and odd partial sums, then added)
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
            xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
        }
    }
}

static inline void gr_fwht128_simd(thread float* v, ushort lane) {
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2; v[1] = a1 + a3; v[2] = a0 - a2; v[3] = a1 - a3;
#pragma unroll
    for (uint mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = simd_shuffle_xor(v[i], ushort(mask));
            v[i] = upper ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

// Fused gr_up + FWHT128 (raw Plane 0 + optional half Plane 0): grid (n / 128), 256 threads (8 simdgroups).
// Each threadgroup computes one 128-element FWHT block (8 chunks of 16) while keeping lo hot in TG memory,
// then rotates in-place and writes coalesced float4/half4 to Plane 0 — eliminates 80 act_rot dispatches/barriers/token!
template <int F>
kernel void gr_up_rot_f(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                        device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                        constant GrArgs& a [[buffer(4)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float lo_tg[8][256];
    threadgroup float gate[8][4][16];
    threadgroup float out128[8][128];
    threadgroup uint notab[1];
    const int n = int(a.n_embd), lr = int(a.hc_lr), hc = int(a.hc);
    const int d_blk = int(tg.x) * 128;
    for (int t = 0; t < GR_NTOK; ++t) {
        for (int i = int(tid); i < lr; i += 256) lo_tg[t][i] = lo[t * lr + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    constexpr int UNIT = fmt<F>::UNIT;
    const uint rb = uint(lr / fmt<F>::QK * fmt<F>::BB);
    const int U = lr / UNIT;
    const int tj = tid / 16, j = tid & 15;
    for (int b16 = 0; b16 < 8; ++b16) {
        const int d = d_blk + b16 * 16 + dl;
        device const uchar* w = w_up + ulong(c * n + d) * rb;
        float acc[8];
        for (int t = 0; t < GR_NTOK; ++t) acc[t] = 0.0f;
        for (int u = li; u < U; u += 4) {
            float q[UNIT];
            float4 sc;
            Dec<F>::run(w, u, q, sc, notab);
            for (int t = 0; t < GR_NTOK; ++t) {
                float xs[UNIT], xsum[2] = {0.0f, 0.0f};
                for (int k = 0; k < UNIT; k += 16) load16((threadgroup const float*)(lo_tg[t] + UNIT * u + k), xs + k);
                acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
            }
        }
        for (int t = 0; t < GR_NTOK; ++t) {
            const float v = lane_sum<4>(acc[t]);
            if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tj < GR_NTOK) {
            const int dd = d_blk + b16 * 16 + j;
            float m = 0.0f;
            for (int cc = 0; cc < hc; ++cc) m = fma(xn[(tj * hc + cc) * n + dd], gate[tj][cc][j], m);
            out128[tj][b16 * 16 + j] = m / float(hc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (int(sg) < GR_NTOK) {
        const uint t = uint(sg);
        float v[4] = {out128[t][lane * 4 + 0], out128[t][lane * 4 + 1], out128[t][lane * 4 + 2], out128[t][lane * 4 + 3]};
        gr_fwht128_simd(v, lane);
        const uint plane = a.n_tok * uint(n);
        const uint at = t * uint(n) + uint(d_blk) + uint(lane) * 4;
        *(device float4*)(xp + at) = float4(v[0], v[1], v[2], v[3]);
        if (xh16) {
            device half* xh = (device half*)(xp + 4 * plane + plane / 16);
            *(device half4*)(xh + at) = half4(half(v[0]), half(v[1]), half(v[2]), half(v[3]));
        }
    }
}

template [[host_name("gr_up_rot")]] kernel decltype(gr_up_rot_f<T_BF16>) gr_up_rot_f<T_BF16>;
template [[host_name("gr_up_rot_q8")]] kernel decltype(gr_up_rot_f<T_Q8_0>) gr_up_rot_f<T_Q8_0>;
template [[host_name("gr_up_rot_q5")]] kernel decltype(gr_up_rot_f<T_Q5_0>) gr_up_rot_f<T_Q5_0>;
template [[host_name("gr_up_rot_q4")]] kernel decltype(gr_up_rot_f<T_Q4_0>) gr_up_rot_f<T_Q4_0>;

#define GRD(S, K) template [[host_name("gr_down_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_BF16>) gr_down_f<S, K, T_BF16, T_BF16>; \
    template [[host_name("gr_down_bf16f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_F32>) gr_down_f<S, K, T_BF16, T_F32>; \
    template [[host_name("gr_down_q8_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_Q8_0>) gr_down_f<S, K, T_Q8_0, T_Q8_0>; \
    template [[host_name("gr_down_q8f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_F32>) gr_down_f<S, K, T_Q8_0, T_F32>;
GRD(8, 8) GRD(8, 4) GRD(4, 4) GRD(4, 2) GRD(16, 16) GRD(16, 8)
template [[host_name("gr_up")]] kernel decltype(gr_up_f<T_BF16>) gr_up_f<T_BF16>;
template [[host_name("gr_up_q8")]] kernel decltype(gr_up_f<T_Q8_0>) gr_up_f<T_Q8_0>;
// the prefetching variants (the engine's default; STRATA_METAL_HCLD=0 keeps the originals above)
template [[host_name("gr_downp_q8_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>) gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>;
template [[host_name("gr_downp_q8f_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_F32, 1>) gr_down_f<8, 8, T_Q8_0, T_F32, 1>;
template [[host_name("gr_downp_bf16f_8_8")]] kernel decltype(gr_down_f<8, 8, T_BF16, T_F32, 1>) gr_down_f<8, 8, T_BF16, T_F32, 1>;
template [[host_name("gr_upp_q8")]] kernel decltype(gr_up_f<T_Q8_0, 1>) gr_up_f<T_Q8_0, 1>;
template [[host_name("gr_down_q5_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q5_0, T_Q8_0>) gr_down_f<8, 8, T_Q5_0, T_Q8_0>;
template [[host_name("gr_down_q5f_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q5_0, T_F32>) gr_down_f<8, 8, T_Q5_0, T_F32>;
template [[host_name("gr_up_q5")]] kernel decltype(gr_up_f<T_Q5_0>) gr_up_f<T_Q5_0>;
template [[host_name("gr_down_q4_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q4_0, T_Q8_0>) gr_down_f<8, 8, T_Q4_0, T_Q8_0>;
template [[host_name("gr_down_q4f_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q4_0, T_F32>) gr_down_f<8, 8, T_Q4_0, T_F32>;
template [[host_name("gr_up_q4")]] kernel decltype(gr_up_f<T_Q4_0>) gr_up_f<T_Q4_0>;

// v16: row-grouped compact Q8_0 gr_down (down AND inject rows Q8_0; KS = 8 simdgroups).  Each simdgroup (K slice ks) owns R
// rows: per row the lane -> unit map (u = u0 + lane, step 32), the per-lane FMA chains (unit_combine<32>'s s0..s3 order),
// simd_sum and the fixed k = 0..7 merge are exactly gr_down_f<8, 8, Q8_0, Q8_0>'s, so every lo / inject value is bitwise the
// same; the 32 int8 weights live in 8 char4 registers (not float q[32] + xs[32]) and each token's x slice is read once per
// unit for all R rows (R x less L1/L2 traffic on xn).
template <int R>
kernel void gr_down_q8r(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                        device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                        device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                        uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                        ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int KS = 8;
    threadgroup float red[KS * R * 8];
    const int ks = int(sg);
    const int nrows = int(a.hc_lr + a.hc);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / 32 * 34);
    device const uchar* rp[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = min(int(tg.x) * R + r, nrows - 1);
        rp[r] = rr < int(a.hc_lr) ? w_down + ulong(rr) * rb : w_inject + ulong(rr - int(a.hc_lr)) * rb;
    }
    float acc[R][8];
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int t = 0; t < 8; ++t) acc[r][t] = 0.0f;
    const int U = nin / 32, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + int(lane); u < u1; u += 32) {
        char4 qa[R][4], qb[R][4];
        float dd[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            device const uchar* b = rp[r] + ulong(u) * 34;
            dd[r] = rdh(b);
            device const ushort* p = (device const ushort*)(b + 2);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                qa[r][k] = as_type<char4>(uint(p[2 * k]) | (uint(p[2 * k + 1]) << 16));
                qb[r][k] = as_type<char4>(uint(p[8 + 2 * k]) | (uint(p[8 + 2 * k + 1]) << 16));
            }
        }
#pragma unroll
        for (int t = 0; t < GR_NTOK; ++t) {
            device const float4* fp0 = (device const float4*)(xn + t * nin + 32 * u);
            device const float4* fp1 = fp0 + 4;
            float s0[R], s1[R], s2[R], s3[R];
#pragma unroll
            for (int r = 0; r < R; ++r) { s0[r] = 0.0f; s1[r] = 0.0f; s2[r] = 0.0f; s3[r] = 0.0f; }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float4 va = fp0[k], vb = fp1[k];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float4 wa = float4(qa[r][k]), wb = float4(qb[r][k]);
                    s0[r] = fma(wa.x, va.x, s0[r]);
                    s1[r] = fma(wa.y, va.y, s1[r]);
                    s2[r] = fma(wb.x, vb.x, s2[r]);
                    s3[r] = fma(wb.y, vb.y, s3[r]);
                    s0[r] = fma(wa.z, va.z, s0[r]);
                    s1[r] = fma(wa.w, va.w, s1[r]);
                    s2[r] = fma(wb.z, vb.z, s2[r]);
                    s3[r] = fma(wb.w, vb.w, s3[r]);
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r][t] += dd[r] * (s0[r] + s1[r]) + dd[r] * (s2[r] + s3[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r)
        for (int t = 0; t < GR_NTOK; ++t) {
            const float v = simd_sum(acc[r][t]);
            if (lane == 0) red[(ks * R + r) * 8 + t] = v;
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && int(lane) < GR_NTOK) {
        const int t = int(lane);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = int(tg.x) * R + r;
            if (row >= nrows) continue;
            float v = 0.0f;
            for (int k = 0; k < KS; ++k) v += red[(k * R + r) * 8 + t];
            if (row < int(a.hc_lr)) {
                const float z = v / float(a.hc);
                lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
            } else {
                inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
            }
        }
    }
}
template [[host_name("gr_down_q8r_2")]] kernel decltype(gr_down_q8r<2>) gr_down_q8r<2>;
template [[host_name("gr_down_q8r_4")]] kernel decltype(gr_down_q8r<4>) gr_down_q8r<4>;
