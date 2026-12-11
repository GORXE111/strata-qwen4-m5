// q4m_moe.metal - the routed experts of a Qwen4-35B-A3B .strata file (per-expert S_K codes 1..8, FWHT-128 convention of Ling's expert body) for the
// decode window.  Compiled after sk_codes.metal in the same library (it uses sk_row_dot / sk_sb_bytes).
//
//   expert body (Section 4 of the file, at ExpertDesc.off): fp16 S_xd[n_ff] | W_gu [2 n_ff, n_embd] in gu_code (gate rows, then up rows) | W_dn [n_embd, n_ff] at dn_off in dn_code
//   x_h = FWHT128(x);  gu = W_gu x_h;  a = silu(gate) * up / S_xd;  a_h = FWHT128(a);  y = W_dn a_h
// One pair p = token * topk + slot per row of the grids; ids come from moe_route (the window's router), weights are applied by q4m_combine.

struct SxDesc { ulong off; int gu_code; int dn_code; int dn_off; int body_bytes; };
struct SxArgs { int layer_base; int topk; int n_embd; int n_ff; int n_tok; int sxd; };   // sxd: 1 = the expert body starts with fp16 S_xd[n_ff] (the trunk tiers), 0 = it does not (MTP.strata: W_gu at 0, no scaling)

constant bool SX_XH16 [[function_constant(25)]];
constant bool sx_xh16 = is_function_constant_defined(SX_XH16) && SX_XH16;
constant bool SX_XRAW [[function_constant(26)]];
constant bool sx_xraw = is_function_constant_defined(SX_XRAW) && SX_XRAW;
constant bool SX_FAST4 [[function_constant(28)]];
constant bool sx_fast4 = is_function_constant_defined(SX_FAST4) && SX_FAST4;
constant bool SX_F16 [[function_constant(29)]];
constant bool sx_f16 = is_function_constant_defined(SX_F16) && SX_F16;
constant bool SX_BAL5 [[function_constant(30)]];
constant bool sx_bal5 = is_function_constant_defined(SX_BAL5) && SX_BAL5;

// threadgroup table: [0, 512) the E8P magnitudes (8 bytes an entry, as two uints), [512, 768) the five trits of a byte as 2-bit fields (digit 0 lowest)
constant int QM_TAB = 768;
static inline void qm_load_tab(threadgroup uint* tab, uint tid, uint nthr) {
    for (uint i = tid; i < 512; i += nthr)
        tab[i] = uint(E8P_TAB[4 * i]) | (uint(E8P_TAB[4 * i + 1]) << 8) | (uint(E8P_TAB[4 * i + 2]) << 16) | (uint(E8P_TAB[4 * i + 3]) << 24);
    for (uint v = tid; v < 256; v += nthr) {
        uint x = 0, t = v;
        for (int d = 0; d < 5; ++d) { x |= (t % 3u) << (2 * d); t /= 3u; }
        tab[512 + v] = v < 243 ? x : 0x155u;
    }
}

// weights j .. j+3 (j % 4 == 0) of a superblock payload (the code's centre removed), as in sk_load8
template <int CODE>
static inline float4 qm_q4(device const uchar* pl, int j, threadgroup const uint* tab) {
    if (CODE == 8) {
        device const ushort* p = (device const ushort*)(pl + j);
        const char2 c0 = as_type<char2>(p[0]), c1 = as_type<char2>(p[1]);
        return float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y));
    }
    if (CODE == 7) {
        const uint pr = *(device const ushort*)(pl + 2 * (j >> 3));
        const uint idx = pr & 255u, sg = (pr >> 8) >> (j & 4);
        const float4 m = float4(as_type<uchar4>(tab[2 * idx + ((j >> 2) & 1)]));
        return float4((sg & 1u) ? -m.x : m.x, (sg & 2u) ? -m.y : m.y, (sg & 4u) ? -m.z : m.z, (sg & 8u) ? -m.w : m.w);
    }
    if (CODE == 1) {
        const int b0 = j / 5, r0 = j - b0 * 5;
        const uint x = (tab[512 + pl[b0]] | (tab[512 + pl[b0 + 1]] << 10)) >> (2 * r0);
        return float4(float(x & 3u), float((x >> 2) & 3u), float((x >> 4) & 3u), float((x >> 6) & 3u)) - 1.0f;
    }
    if (CODE == 2 || CODE == 3) {
        const uint c = pl[j >> 2];
        float4 q = float4(float(c & 3u), float((c >> 2) & 3u), float((c >> 4) & 3u), float((c >> 6) & 3u));
        if (CODE == 3) {
            const uint hb = uint(pl[64 + (j >> 3)]) >> (j & 4);
            q += float4(float((hb & 1u) << 2), float((hb & 2u) << 1), float(hb & 4u), float((hb & 8u) >> 1));
        }
        return q - (CODE == 2 ? 1.5f : 3.5f);
    }
    const uint u = *(device const ushort*)(pl + (j >> 1));
    float4 q = float4(float(u & 15u), float((u >> 4) & 15u), float((u >> 8) & 15u), float((u >> 12) & 15u));
    if (CODE == 5) {
        const uint hb = uint(pl[128 + (j >> 3)]) >> (j & 4);
        q += float4(float((hb & 1u) << 4), float((hb & 2u) << 3), float((hb & 4u) << 2), float((hb & 8u) << 1));
    } else if (CODE == 6) {
        const uint h = pl[128 + (j >> 2)];
        q += float4(float((h & 3u) << 4), float(((h >> 2) & 3u) << 4), float(((h >> 4) & 3u) << 4), float(((h >> 6) & 3u) << 4));
    }
    return q - (CODE == 4 ? 7.5f : CODE == 5 ? 15.5f : 31.5f);
}

inline int sk_sb_rt(int code) { return code == 1 ? 58 : (code == 2 || code == 7) ? 70 : code == 3 ? 102 : code == 4 ? 134 : code == 5 ? 166 : code == 6 ? 198 : 262; }

inline float sk_dot_code(int code, device const uchar* rowp, int nsb, device const float* x, uint lane) {
    float acc[1] = {0.0f};
    switch (code) {
        case 1: sk_row_dot<1, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 2: sk_row_dot<2, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 3: sk_row_dot<3, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 4: sk_row_dot<4, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 5: sk_row_dot<5, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 6: sk_row_dot<6, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        case 7: sk_row_dot<7, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
        default: sk_row_dot<8, 1>(rowp, nsb, x, nsb * 256, 1, 0, lane, acc); break;
    }
    return acc[0];
}

// FWHT-128 of a 128-block held 4 values per lane of a simdgroup (lane l: elements 4l..4l+3), normalised by 1/sqrt(128): Ling's fwht128_simd
inline void q4m_fwht128_simd(thread float* v, uint lane) {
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

// y[row] = FWHT128(x[row]) per 128-block, rows of `n` floats; grid (n / 128 / 4, rows), 128 threads
kernel void q4m_fwht128(device const float* x [[buffer(0)]], device float* y [[buffer(1)]], constant int& n [[buffer(2)]],
                        uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int blk = int(gid.x) * 4 + int(tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31;
    const ulong at = (ulong)gid.y * n + (ulong)blk * 128 + lane * 4;
    const float4 f = *(device const float4*)(x + at);
    float v[4] = {f.x, f.y, f.z, f.w};
    q4m_fwht128_simd(v, lane);
    *(device float4*)(y + at) = float4(v[0], v[1], v[2], v[3]);
}

// Dense weights stored in the .strata's own rotated domain (W' = W H128 on K: qwen4exp.dense_rot): y = W x = W' FWHT128(x).
// q4m_act_rot: FWHT-128 of every 128-block of the raw plane of a prepared activation IN PLACE, then the other planes and the per-16 sums re-derived from it
// exactly as units.metal's xprep writes them (XP = [4 kinds][n_tok][n], then S16 [n_tok][n / 16]; n_tok = the plane stride MAXT).  grid (n / 128 / 4, rows), 128 threads
// the planes of a prepared activation for the 4 values a lane holds after the FWHT (xprep's arithmetic)
inline void q4m_put_planes(device float* xp, thread const float* v, uint t, uint blk, uint lane, uint n, uint n_tok) {
    const uint plane = n_tok * n;
    const uint at = t * n + blk * 128 + lane * 4;
    if (sx_xraw) {
        *(device float4*)(xp + at) = float4(v[0], v[1], v[2], v[3]);
        if (sx_xh16) {
            device half* xh = (device half*)(xp + 4 * plane + plane / 16);
            *(device half4*)(xh + at) = half4(half(v[0]), half(v[1]), half(v[2]), half(v[3]));
        }
        return;
    }
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint j = (lane * 4 + uint(i)) & 15;
        xp[at + i] = v[i];
        xp[plane + at + i] = v[i] * q2s[j & 7];
        xp[2 * plane + at + i] = v[i] * p4s[j & 3];
        xp[3 * plane + at + i] = (j & 1) ? v[i] * 0.00390625f : v[i];
        s += v[i];
    }
    s += simd_shuffle_xor(s, ushort(1));
    s += simd_shuffle_xor(s, ushort(2));
    if ((lane & 3) == 0) xp[4 * plane + t * (n / 16) + ((blk * 128 + lane * 4) >> 4)] = s;
    if (sx_xh16) {
        device half* xh = (device half*)(xp + 4 * plane + plane / 16);
        const float q2b[4] = {1.0f, 0.25f, 0.0625f, 0.015625f};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint jj = (lane * 4 + uint(i)) & 15;
            xh[at + i] = half(v[i]);
            xh[plane + at + i] = half(v[i] * q2b[jj & 3]);
            xh[2 * plane + at + i] = half((jj & 1) ? v[i] * 0.00390625f : v[i]);
        }
    }
}

kernel void q4m_act_rot(device float* xp [[buffer(0)]], constant uint& n [[buffer(1)]], constant uint& n_tok [[buffer(2)]],
                        uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint blk = gid.x * 4 + (tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31, t = gid.y;
    const float4 f = *(device const float4*)(xp + t * n + blk * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    q4m_fwht128_simd(v, lane);
    q4m_put_planes(xp, v, t, blk, lane, n, n_tok);
}

// swiglu_prep (glue.metal: h = silu(g) * u of the shared expert) and q4m_act_rot in one: the prepared activation of the shared expert's down GEMM in the rotated domain.
// grid (n / 128 / 4, rows), 128 threads
kernel void q4m_swiglu_rot(device const float* g [[buffer(0)]], device const float* u [[buffer(1)]], device float* xp [[buffer(2)]], constant uint& n [[buffer(3)]],
                           constant uint& n_tok [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint blk = gid.x * 4 + (tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31, t = gid.y;
    const uint at = t * n + blk * 128 + lane * 4;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float gv = g[at + i];
        v[i] = gv / (1.0f + exp(-gv)) * u[at + i];
    }
    q4m_fwht128_simd(v, lane);
    q4m_put_planes(xp, v, t, blk, lane, n, n_tok);
}

// Wh[row] = FWHT128(Wh[row]) per 128-block, in place, fp16 rows of `n` (the prompt chain's de-rotation of the dense weights dq_f16 has dequantized: W = W' H128);
// grid (n / 128 / 4, rows), 128 threads
kernel void q4m_unrot_f16(device half* Wh [[buffer(0)]], constant uint& n [[buffer(1)]], uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint blk = gid.x * 4 + (tid >> 5);
    if (blk * 128 >= n) return;
    const uint lane = tid & 31;
    const ulong at = (ulong)gid.y * n + (ulong)blk * 128 + lane * 4;
    const half4 h = *(device const half4*)(Wh + at);
    float v[4] = {float(h.x), float(h.y), float(h.z), float(h.w)};
    q4m_fwht128_simd(v, lane);
    *(device half4*)(Wh + at) = half4(half(v[0]), half(v[1]), half(v[2]), half(v[3]));
}

// gu[p][r] = W_gu(row r) . xr[token]; grid (2 n_ff / 4, P), 128 threads (a simdgroup per row)
kernel void q4m_moe_gu(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* ids [[buffer(2)]],
                       device const float* xr [[buffer(3)]], device float* gu [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int rows = 2 * a.n_ff;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const int p = int(gid.y), token = p / a.topk;
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + ids[p]];
    const int nsb = a.n_embd >> 8;
    device const uchar* rowp = sec4 + d.off + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0) + (ulong)row * nsb * sk_sb_rt(d.gu_code);
    float acc = sk_dot_code(d.gu_code, rowp, nsb, xr + (ulong)token * a.n_embd, lane);
    acc = simd_sum(acc);
    if (lane == 0) gu[(ulong)p * rows + row] = acc;
}

// act[p] = FWHT128(silu(gate) * up / S_xd); grid P, n_ff / 128 simdgroups
kernel void q4m_moe_act(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* ids [[buffer(2)]],
                        device const float* gu [[buffer(3)]], device float* act [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                        uint p [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint lane = tid & 31, b = tid >> 5;
    device const half* sxd = (device const half*)(sec4 + desc[a.layer_base + ids[p]].off);
    device const float* g = gu + (ulong)p * 2 * a.n_ff;
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = int(b) * 128 + int(lane) * 4 + i;
        const float gv = g[e];
        v[i] = (gv / (1.0f + exp(-gv))) * g[a.n_ff + e] / (a.sxd ? float(sxd[e]) : 1.0f);
    }
    q4m_fwht128_simd(v, lane);
    *(device float4*)(act + (ulong)p * a.n_ff + b * 128 + lane * 4) = float4(v[0], v[1], v[2], v[3]);
}

// ye[p][r] = W_dn(row r) . act[p]; grid (n_embd / 4, P), 128 threads
kernel void q4m_moe_dn(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* ids [[buffer(2)]],
                       device const float* act [[buffer(3)]], device float* ye [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= a.n_embd) return;
    const int p = int(gid.y);
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + ids[p]];
    const int nsb = a.n_ff >> 8;
    device const uchar* rowp = sec4 + d.off + (ulong)d.dn_off + (ulong)row * nsb * sk_sb_rt(d.dn_code);
    float acc = sk_dot_code(d.dn_code, rowp, nsb, act + (ulong)p * a.n_ff, lane);
    acc = simd_sum(acc);
    if (lane == 0) ye[(ulong)p * a.n_embd + row] = acc;
}

// bo[t][d] = sum_k w[t][k] * ye[t * topk + k][d] + sigmoid(sg[t]) * ysh[t][d];  one thread per element
kernel void q4m_combine(device const float* ye [[buffer(0)]], device const float* w [[buffer(1)]], device const float* ysh [[buffer(2)]],
                        device const float* sg [[buffer(3)]], device float* bo [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                        uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd, d = gid % a.n_embd;
    if (int(t) >= a.n_tok) return;
    float s = 0.0f;
    for (int k = 0; k < a.topk; ++k) s += w[t * a.topk + k] * ye[((ulong)t * a.topk + k) * a.n_embd + d];
    const float gs = 1.0f / (1.0f + exp(-sg[t]));
    bo[gid] = fma(gs, ysh[gid], s);
}

// Fused W_dn + weighted combine across all topk routed experts + gated shared expert residual:
// eliminates ye_ DRAM write/read, reduces threadgroups 8x (4096 -> 512), and removes 40 barrier groups/token.
// grid (n_embd / 4, n_tok), 128 threads (4 simdgroups = 4 output rows per threadgroup)
kernel void q4m_moe_dn_combine(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                               device const int* ids [[buffer(2)]], device const float* wts [[buffer(3)]],
                               device const float* act [[buffer(4)]], device const float* ysh [[buffer(5)]],
                               device const float* sg [[buffer(6)]], device float* bo [[buffer(7)]],
                               constant SxArgs& a [[buffer(8)]],
                               uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= a.n_embd) return;
    const int t = int(gid.y);
    const uint lane = tid & 31;
    const int nsb = a.n_ff >> 8;
    float total = 0.0f;
    for (int k = 0; k < a.topk; ++k) {
        const int p = t * a.topk + k;
        const SxDesc d = desc[a.layer_base + ids[p]];
        device const uchar* rowp = sec4 + d.off + (ulong)d.dn_off + (ulong)row * nsb * sk_sb_rt(d.dn_code);
        float acc = sk_dot_code(d.dn_code, rowp, nsb, act + (ulong)p * a.n_ff, lane);
        acc = simd_sum(acc);
        if (lane == 0) total = fma(wts[p], acc, total);
    }
    if (lane == 0) {
        const float gs = 1.0f / (1.0f + exp(-sg[t]));
        bo[(ulong)t * a.n_embd + row] = fma(gs, ysh[(ulong)t * a.n_embd + row], total);
    }
}

// Fast TG-LUT 8-weight unpack into half4 pair (exact for codes 1..8)
template <int CODE>
static inline void sk_load8_h(device const uchar* pl, uint lane, int b0, int r0, threadgroup const uint* tab, thread half4& q0, thread half4& q1) {
    if (CODE == 1) {
        uint w = (tab[512 + pl[b0]] | (tab[512 + pl[b0 + 1]] << 10)) >> (2 * r0);
        if (r0 >= 3) w |= tab[512 + pl[b0 + 2]] << (20 - 2 * r0);
        q0 = half4(half(w & 3u), half((w >> 2) & 3u), half((w >> 4) & 3u), half((w >> 6) & 3u)) - 1.0h;
        q1 = half4(half((w >> 8) & 3u), half((w >> 10) & 3u), half((w >> 12) & 3u), half((w >> 14) & 3u)) - 1.0h;
        return;
    }
    if (CODE == 7) {
        const ushort pr = *(device const ushort*)(pl + 2 * lane);
        const uint idx = pr & 255u, sg = pr >> 8;
        const uchar4 m0 = as_type<uchar4>(tab[2 * idx]);
        const uchar4 m1 = as_type<uchar4>(tab[2 * idx + 1]);
        q0 = half4((sg & 1u) ? -half(m0.x) : half(m0.x), (sg & 2u) ? -half(m0.y) : half(m0.y),
                   (sg & 4u) ? -half(m0.z) : half(m0.z), (sg & 8u) ? -half(m0.w) : half(m0.w));
        q1 = half4((sg & 16u) ? -half(m1.x) : half(m1.x), (sg & 32u) ? -half(m1.y) : half(m1.y),
                   (sg & 64u) ? -half(m1.z) : half(m1.z), (sg & 128u) ? -half(m1.w) : half(m1.w));
        return;
    }
    if (CODE == 2 || CODE == 3) {
        const ushort u = *(device const ushort*)(pl + 2 * lane);
        if (CODE == 3) {
            const uint hb = pl[64 + lane];
            q0 = half4(half((u & 3u) | ((hb & 1u) << 2)), half(((u >> 2) & 3u) | ((hb & 2u) << 1)),
                       half(((u >> 4) & 3u) | (hb & 4u)), half(((u >> 6) & 3u) | ((hb & 8u) >> 1))) - 3.5h;
            q1 = half4(half(((u >> 8) & 3u) | ((hb & 16u) >> 2)), half(((u >> 10) & 3u) | ((hb & 32u) >> 3)),
                       half(((u >> 12) & 3u) | ((hb & 64u) >> 4)), half(((u >> 14) & 3u) | ((hb & 128u) >> 5))) - 3.5h;
        } else {
            q0 = half4(half(u & 3u), half((u >> 2) & 3u), half((u >> 4) & 3u), half((u >> 6) & 3u)) - 1.5h;
            q1 = half4(half((u >> 8) & 3u), half((u >> 10) & 3u), half((u >> 12) & 3u), half((u >> 14) & 3u)) - 1.5h;
        }
        return;
    }
    if (CODE == 8) {
        device const ushort* p = (device const ushort*)(pl + 8 * lane);
        const char2 c0 = as_type<char2>(p[0]), c1 = as_type<char2>(p[1]), c2 = as_type<char2>(p[2]), c3 = as_type<char2>(p[3]);
        q0 = half4(half(c0.x), half(c0.y), half(c1.x), half(c1.y));
        q1 = half4(half(c2.x), half(c2.y), half(c3.x), half(c3.y));
        return;
    }
    device const ushort* p = (device const ushort*)(pl + 4 * lane);
    const uint u0 = p[0], u1 = p[1];
    q0 = half4(half(u0 & 15u), half((u0 >> 4) & 15u), half((u0 >> 8) & 15u), half((u0 >> 12) & 15u));
    q1 = half4(half(u1 & 15u), half((u1 >> 4) & 15u), half((u1 >> 8) & 15u), half((u1 >> 12) & 15u));
    if (CODE == 5) {
        const uint hb = pl[128 + lane];
        q0 += half4(half((hb & 1u) << 4), half((hb & 2u) << 3), half((hb & 4u) << 2), half((hb & 8u) << 1));
        q1 += half4(half(hb & 16u), half((hb & 32u) >> 1), half((hb & 64u) >> 2), half((hb & 128u) >> 3));
    } else if (CODE == 6) {
        const ushort h = *(device const ushort*)(pl + 128 + 2 * lane);
        q0 += half4(half((h & 3u) << 4), half(((h >> 2) & 3u) << 4), half(((h >> 4) & 3u) << 4), half(((h >> 6) & 3u) << 4));
        q1 += half4(half(((h >> 8) & 3u) << 4), half(((h >> 10) & 3u) << 4), half(((h >> 12) & 3u) << 4), half(((h >> 14) & 3u) << 4));
    }
    const half ctr = CODE == 4 ? 7.5h : CODE == 5 ? 15.5h : 31.5h;
    q0 -= ctr; q1 -= ctr;
}

// Paired 2-row dot against threadgroup activation buffer (exact FP32 when !sx_f16, half4 when sx_f16)
template <int CODE>
static inline void sk_dot2_tg(device const uchar* r0p, device const uchar* r1p, int nsb, threadgroup const float* xf,
                              uint lane, int b0, int r0, threadgroup const uint* tab, thread float& a0, thread float& a1) {
    const int g = int(lane >> 3);
    constexpr int SBB = sk_sb_bytes(CODE);
    a0 = 0.0f; a1 = 0.0f;
#pragma clang loop unroll_count(2)
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* b_0 = r0p + sb * SBB;
        device const uchar* b_1 = r1p + sb * SBB;
        const float e0 = sk_eff(b_0, g), e1 = sk_eff(b_1, g);
        half4 q0a, q0b, q1a, q1b;
        sk_load8_h<CODE>(b_0 + 6, lane, b0, r0, tab, q0a, q0b);
        sk_load8_h<CODE>(b_1 + 6, lane, b0, r0, tab, q1a, q1b);
        if (sx_f16) {
            threadgroup const half4* xp = (threadgroup const half4*)((threadgroup const half*)xf + sb * 256 + int(lane) * 8);
            const half4 xa = xp[0], xb = xp[1];
            a0 = fma(e0, float(dot(q0a, xa) + dot(q0b, xb)), a0);
            a1 = fma(e1, float(dot(q1a, xa) + dot(q1b, xb)), a1);
        } else {
            threadgroup const float4* fp = (threadgroup const float4*)(xf + sb * 256 + int(lane) * 8);
            const float4 fa = fp[0], fb = fp[1];
            a0 = fma(e0, dot(float4(q0a), fa) + dot(float4(q0b), fb), a0);
            a1 = fma(e1, dot(float4(q1a), fa) + dot(float4(q1b), fb), a1);
        }
    }
}

static inline void sk_dot2_tg_rt(int code, device const uchar* r0p, device const uchar* r1p, int nsb, threadgroup const float* xf,
                                 uint lane, int b0, int r0, threadgroup const uint* tab, thread float& a0, thread float& a1) {
    if (sx_fast4) {
        switch (code) {
            case 1: sk_dot2_tg<1>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
            case 3: sk_dot2_tg<3>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
            case 4: sk_dot2_tg<4>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
            default: sk_dot2_tg<7>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        }
        return;
    }
    switch (code) {
        case 1: sk_dot2_tg<1>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        case 2: sk_dot2_tg<2>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        case 3: sk_dot2_tg<3>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        case 4: sk_dot2_tg<4>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        case 5: sk_dot2_tg<5>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        case 6: sk_dot2_tg<6>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        case 7: sk_dot2_tg<7>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
        default: sk_dot2_tg<8>(r0p, r1p, nsb, xf, lane, b0, r0, tab, a0, a1); break;
    }
}

// Fused W_gu + silu(gate)*up/sxd + FWHT128 -> act:
// Eliminates sgu_ DRAM write/read, 40 q4m_moe_act dispatches + 40 barriers/token, stages xr once in exact FP32 TG memory,
// pairs (gate, up) rows so xr is read once per pair, and uses TG LUTs for E8P/S1.5 (0.000000 bit-exact FP32 when !sx_f16!).
// grid (n_ff / 128, P), 256 threads (8 simdgroups x 16 rows = 128 elements = 1 FWHT128 block).
kernel void q4m_moe_gu_act(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                           device const int* ids [[buffer(2)]], device const float* xr [[buffer(3)]],
                           device float* act [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                           uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xf[2048];
    threadgroup float out128[128];
    threadgroup uint tab[QM_TAB];
    const int p = int(gid.y), token = p / a.topk;
    const SxDesc d = desc[a.layer_base + ids[p]];
    const int n_embd = a.n_embd, nsb = n_embd >> 8;
    device const float4* xsrc = (device const float4*)(xr + (ulong)token * n_embd);
    if (sx_f16) {
        threadgroup half4* xdst = (threadgroup half4*)((threadgroup half*)xf);
        for (uint i = tid; i < uint(n_embd >> 2); i += 256) xdst[i] = half4(xsrc[i]);
    } else {
        threadgroup float4* xdst = (threadgroup float4*)xf;
        for (uint i = tid; i < uint(n_embd >> 2); i += 256) xdst[i] = xsrc[i];
    }
    if (d.gu_code == 1 || d.gu_code == 7) qm_load_tab(tab, tid, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg = tid >> 5, lane = tid & 31;
    const int idx0 = int(lane) * 8;
    const int b0 = idx0 / 5, r0 = idx0 - b0 * 5;
    const ulong row_b = (ulong)nsb * sk_sb_rt(d.gu_code);
    device const uchar* wbase = sec4 + d.off + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0);
    device const half* sxd = (device const half*)(sec4 + d.off);
    const int r_blk = int(gid.x) * 128;
    const int r_start = r_blk + int(sg) * 16;
    for (int i = 0; i < 16; ++i) {
        const int r = r_start + i;
        device const uchar* rg = wbase + (ulong)r * row_b;
        device const uchar* ru = wbase + (ulong)(a.n_ff + r) * row_b;
        float ag, au;
        sk_dot2_tg_rt(d.gu_code, rg, ru, nsb, xf, lane, b0, r0, tab, ag, au);
        ag = simd_sum(ag);
        au = simd_sum(au);
        if (lane == 0) {
            out128[int(sg) * 16 + i] = (ag / (1.0f + exp(-ag))) * au / (a.sxd ? float(sxd[r]) : 1.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v[4] = {out128[lane * 4 + 0], out128[lane * 4 + 1], out128[lane * 4 + 2], out128[lane * 4 + 3]};
        q4m_fwht128_simd(v, lane);
        *(device float4*)(act + (ulong)p * a.n_ff + r_blk + lane * 4) = float4(v[0], v[1], v[2], v[3]);
    }
}

// Optimized W_dn + weighted combine: stages all topk=8 experts' act[512] into exact FP32 TG memory once per TG,
// processes NR=2 rows/simdgroup (16 rows/TG) with TG LUTs (0.000000 bit-exact FP32 when !sx_f16!).
// grid (n_embd / 16, n_tok), 256 threads (8 simdgroups).
kernel void q4m_moe_dn_combine_v2(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                                  device const int* ids [[buffer(2)]], device const float* wts [[buffer(3)]],
                                  device const float* act [[buffer(4)]], device const float* ysh [[buffer(5)]],
                                  device const float* sg_in [[buffer(6)]], device float* bo [[buffer(7)]],
                                  constant SxArgs& a [[buffer(8)]],
                                  uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float af[8 * 512];
    threadgroup uint tab[QM_TAB];
    const int t = int(gid.y);
    const int n_ff = a.n_ff, nsb = n_ff >> 8;
    const uint total_v4 = uint((a.topk * n_ff) >> 2);
    device const float4* asrc = (device const float4*)(act + (ulong)t * a.topk * n_ff);
    if (sx_f16) {
        threadgroup half4* adst = (threadgroup half4*)((threadgroup half*)af);
        for (uint i = tid; i < total_v4; i += 256) adst[i] = half4(asrc[i]);
    } else {
        threadgroup float4* adst = (threadgroup float4*)af;
        for (uint i = tid; i < total_v4; i += 256) adst[i] = asrc[i];
    }
    bool need_tab = false;
    for (int k = 0; k < a.topk; ++k) {
        const int c = desc[a.layer_base + ids[t * a.topk + k]].dn_code;
        if (c == 1 || c == 7) { need_tab = true; break; }
    }
    if (need_tab) qm_load_tab(tab, tid, 256);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg = tid >> 5, lane = tid & 31;
    const int row0 = int(gid.x) * 16 + int(sg) * 2;
    if (row0 >= a.n_embd) return;
    const int idx0 = int(lane) * 8;
    const int b0 = idx0 / 5, r0 = idx0 - b0 * 5;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (int k = 0; k < a.topk; ++k) {
        const int p = t * a.topk + k;
        const SxDesc d = desc[a.layer_base + ids[p]];
        const ulong row_b = (ulong)nsb * sk_sb_rt(d.dn_code);
        device const uchar* r0p = sec4 + d.off + (ulong)d.dn_off + (ulong)row0 * row_b;
        device const uchar* r1p = r0p + row_b;
        float a0, a1;
        threadgroup const float* ak = sx_f16 ? (threadgroup const float*)((threadgroup const half*)af + k * n_ff) : (af + k * n_ff);
        sk_dot2_tg_rt(d.dn_code, r0p, r1p, nsb, ak, lane, b0, r0, tab, a0, a1);
        a0 = simd_sum(a0);
        a1 = simd_sum(a1);
        if (lane == 0) {
            const float w = wts[p];
            tot0 = fma(w, a0, tot0);
            tot1 = fma(w, a1, tot1);
        }
    }
    if (lane == 0) {
        const float gs = 1.0f / (1.0f + exp(-sg_in[t]));
        const ulong base = (ulong)t * a.n_embd + (ulong)row0;
        bo[base]     = fma(gs, ysh[base], tot0);
        bo[base + 1] = fma(gs, ysh[base + 1], tot1);
    }
}

// Compile-time 10-bit packed base-3 table (5 trits/byte -> 2-bit digits 0..2 representing -1,0,+1): 512 B total, zero runtime division!
constant ushort TRIT5_PACKED[256] = {
    0x000u, 0x001u, 0x002u, 0x004u, 0x005u, 0x006u, 0x008u, 0x009u, 0x00au, 0x010u, 0x011u, 0x012u, 0x014u, 0x015u, 0x016u, 0x018u,
    0x019u, 0x01au, 0x020u, 0x021u, 0x022u, 0x024u, 0x025u, 0x026u, 0x028u, 0x029u, 0x02au, 0x040u, 0x041u, 0x042u, 0x044u, 0x045u,
    0x046u, 0x048u, 0x049u, 0x04au, 0x050u, 0x051u, 0x052u, 0x054u, 0x055u, 0x056u, 0x058u, 0x059u, 0x05au, 0x060u, 0x061u, 0x062u,
    0x064u, 0x065u, 0x066u, 0x068u, 0x069u, 0x06au, 0x080u, 0x081u, 0x082u, 0x084u, 0x085u, 0x086u, 0x088u, 0x089u, 0x08au, 0x090u,
    0x091u, 0x092u, 0x094u, 0x095u, 0x096u, 0x098u, 0x099u, 0x09au, 0x0a0u, 0x0a1u, 0x0a2u, 0x0a4u, 0x0a5u, 0x0a6u, 0x0a8u, 0x0a9u,
    0x0aau, 0x100u, 0x101u, 0x102u, 0x104u, 0x105u, 0x106u, 0x108u, 0x109u, 0x10au, 0x110u, 0x111u, 0x112u, 0x114u, 0x115u, 0x116u,
    0x118u, 0x119u, 0x11au, 0x120u, 0x121u, 0x122u, 0x124u, 0x125u, 0x126u, 0x128u, 0x129u, 0x12au, 0x140u, 0x141u, 0x142u, 0x144u,
    0x145u, 0x146u, 0x148u, 0x149u, 0x14au, 0x150u, 0x151u, 0x152u, 0x154u, 0x155u, 0x156u, 0x158u, 0x159u, 0x15au, 0x160u, 0x161u,
    0x162u, 0x164u, 0x165u, 0x166u, 0x168u, 0x169u, 0x16au, 0x180u, 0x181u, 0x182u, 0x184u, 0x185u, 0x186u, 0x188u, 0x189u, 0x18au,
    0x190u, 0x191u, 0x192u, 0x194u, 0x195u, 0x196u, 0x198u, 0x199u, 0x19au, 0x1a0u, 0x1a1u, 0x1a2u, 0x1a4u, 0x1a5u, 0x1a6u, 0x1a8u,
    0x1a9u, 0x1aau, 0x200u, 0x201u, 0x202u, 0x204u, 0x205u, 0x206u, 0x208u, 0x209u, 0x20au, 0x210u, 0x211u, 0x212u, 0x214u, 0x215u,
    0x216u, 0x218u, 0x219u, 0x21au, 0x220u, 0x221u, 0x222u, 0x224u, 0x225u, 0x226u, 0x228u, 0x229u, 0x22au, 0x240u, 0x241u, 0x242u,
    0x244u, 0x245u, 0x246u, 0x248u, 0x249u, 0x24au, 0x250u, 0x251u, 0x252u, 0x254u, 0x255u, 0x256u, 0x258u, 0x259u, 0x25au, 0x260u,
    0x261u, 0x262u, 0x264u, 0x265u, 0x266u, 0x268u, 0x269u, 0x26au, 0x280u, 0x281u, 0x282u, 0x284u, 0x285u, 0x286u, 0x288u, 0x289u,
    0x28au, 0x290u, 0x291u, 0x292u, 0x294u, 0x295u, 0x296u, 0x298u, 0x299u, 0x29au, 0x2a0u, 0x2a1u, 0x2a2u, 0x2a4u, 0x2a5u, 0x2a6u,
    0x2a8u, 0x2a9u, 0x2aau, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u, 0x155u
};

// ---- V6 LPR=8 ultra-wide L1-direct MoE kernels (32 weights/lane -> 1 sk_eff/32w, 3-step sum8, 4 rows/SG!) ----
static inline float q4m_sum8(float v) {
    v += simd_shuffle_xor(v, ushort(4));
    v += simd_shuffle_xor(v, ushort(2));
    v += simd_shuffle_xor(v, ushort(1));
    return v;
}

template <int CODE>
static inline float sk_sb16_raw_f32(device const uchar* pl, uint li16, int b0, int r0,
                                    threadgroup const ushort* ttab, threadgroup const uint* e8tab,
                                    float4 f0, float4 f1, float4 f2, float4 f3,
                                    float4 x0, float4 x1, float4 x2, float4 x3,
                                    float4 f04, float4 f14, float4 f24, float4 f34, float sx) {
    if (CODE == 1) {
        const ulong t0 = ttab[pl[b0]];
        const ulong t1 = ttab[pl[b0 + 1]];
        const ulong t2 = ttab[pl[b0 + 2]];
        const ulong t3 = ttab[pl[b0 + 3]];
        const ulong all = (t0 | (t1 << 10) | (t2 << 20) | (t3 << 30)) >> (2 * r0);
        const uint wa0 = uint(all), wa1 = uint(all >> 8), wb0 = uint(all >> 16), wb1 = uint(all >> 24);
        float s = fma(float(wa0 & 0x03u), x0.x, fma(float(wa0 & 0x0Cu), x0.y, fma(float(wa0 & 0x30u), x0.z, float(wa0 & 0xC0u) * x0.w)));
        s = fma(float(wa1 & 0x03u), x1.x, fma(float(wa1 & 0x0Cu), x1.y, fma(float(wa1 & 0x30u), x1.z, fma(float(wa1 & 0xC0u), x1.w, s))));
        s = fma(float(wb0 & 0x03u), x2.x, fma(float(wb0 & 0x0Cu), x2.y, fma(float(wb0 & 0x30u), x2.z, fma(float(wb0 & 0xC0u), x2.w, s))));
        s = fma(float(wb1 & 0x03u), x3.x, fma(float(wb1 & 0x0Cu), x3.y, fma(float(wb1 & 0x30u), x3.z, fma(float(wb1 & 0xC0u), x3.w, s))));
        return s - sx;
    }
    if (CODE == 3) {
        device const ushort* up = (device const ushort*)(pl + 4 * li16);
        const uint ua = up[0], ub = up[1];
        const uint hb = *(device const ushort*)(pl + 64 + 2 * li16);
        const uint u0 = ua & 0xFFu, u1 = ua >> 8, u2 = ub & 0xFFu, u3 = ub >> 8;
        float s = fma(float(u0 & 0x03u), x0.x, fma(float(u0 & 0x0Cu), x0.y, fma(float(u0 & 0x30u), x0.z, float(u0 & 0xC0u) * x0.w)));
        s = fma(float(u1 & 0x03u), x1.x, fma(float(u1 & 0x0Cu), x1.y, fma(float(u1 & 0x30u), x1.z, fma(float(u1 & 0xC0u), x1.w, s))));
        s = fma(float(u2 & 0x03u), x2.x, fma(float(u2 & 0x0Cu), x2.y, fma(float(u2 & 0x30u), x2.z, fma(float(u2 & 0xC0u), x2.w, s))));
        s = fma(float(u3 & 0x03u), x3.x, fma(float(u3 & 0x0Cu), x3.y, fma(float(u3 & 0x30u), x3.z, fma(float(u3 & 0xC0u), x3.w, s))));
        if (hb & 1u) s += f04.x;
        if (hb & 2u) s += f04.y;
        if (hb & 4u) s += f04.z;
        if (hb & 8u) s += f04.w;
        if (hb & 16u) s += f14.x;
        if (hb & 32u) s += f14.y;
        if (hb & 64u) s += f14.z;
        if (hb & 128u) s += f14.w;
        if (hb & 256u) s += f24.x;
        if (hb & 512u) s += f24.y;
        if (hb & 1024u) s += f24.z;
        if (hb & 2048u) s += f24.w;
        if (hb & 4096u) s += f34.x;
        if (hb & 8192u) s += f34.y;
        if (hb & 16384u) s += f34.z;
        if (hb & 32768u) s += f34.w;
        return fma(-3.5f, sx, s);
    }
    if (CODE == 4) {
        device const ushort* p = (device const ushort*)(pl + 8 * li16);
        const uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
        float s = fma(float(u0 & 0x000Fu), x0.x, fma(float(u0 & 0x00F0u), x0.y, fma(float(u0 & 0x0F00u), x0.z, float(u0 & 0xF000u) * x0.w)));
        s = fma(float(u1 & 0x000Fu), x1.x, fma(float(u1 & 0x00F0u), x1.y, fma(float(u1 & 0x0F00u), x1.z, fma(float(u1 & 0xF000u), x1.w, s))));
        s = fma(float(u2 & 0x000Fu), x2.x, fma(float(u2 & 0x00F0u), x2.y, fma(float(u2 & 0x0F00u), x2.z, fma(float(u2 & 0xF000u), x2.w, s))));
        s = fma(float(u3 & 0x000Fu), x3.x, fma(float(u3 & 0x00F0u), x3.y, fma(float(u3 & 0x0F00u), x3.z, fma(float(u3 & 0xF000u), x3.w, s))));
        return fma(-7.5f, sx, s);
    }
    if (CODE == 5) {
        device const ushort* p = (device const ushort*)(pl + 8 * li16);
        const uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
        const uint hb = *(device const ushort*)(pl + 128 + 2 * li16);
        float s = fma(float(u0 & 0x000Fu), x0.x, fma(float(u0 & 0x00F0u), x0.y, fma(float(u0 & 0x0F00u), x0.z, float(u0 & 0xF000u) * x0.w)));
        s = fma(float(u1 & 0x000Fu), x1.x, fma(float(u1 & 0x00F0u), x1.y, fma(float(u1 & 0x0F00u), x1.z, fma(float(u1 & 0xF000u), x1.w, s))));
        s = fma(float(u2 & 0x000Fu), x2.x, fma(float(u2 & 0x00F0u), x2.y, fma(float(u2 & 0x0F00u), x2.z, fma(float(u2 & 0xF000u), x2.w, s))));
        s = fma(float(u3 & 0x000Fu), x3.x, fma(float(u3 & 0x00F0u), x3.y, fma(float(u3 & 0x0F00u), x3.z, fma(float(u3 & 0xF000u), x3.w, s))));
        if (hb & 1u) s += f04.x;
        if (hb & 2u) s += f04.y;
        if (hb & 4u) s += f04.z;
        if (hb & 8u) s += f04.w;
        if (hb & 16u) s += f14.x;
        if (hb & 32u) s += f14.y;
        if (hb & 64u) s += f14.z;
        if (hb & 128u) s += f14.w;
        if (hb & 256u) s += f24.x;
        if (hb & 512u) s += f24.y;
        if (hb & 1024u) s += f24.z;
        if (hb & 2048u) s += f24.w;
        if (hb & 4096u) s += f34.x;
        if (hb & 8192u) s += f34.y;
        if (hb & 16384u) s += f34.z;
        if (hb & 32768u) s += f34.w;
        return fma(-15.5f, sx, s);
    }
    if (CODE == 6) {
        device const ushort* p = (device const ushort*)(pl + 8 * li16);
        const uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
        device const ushort* hp = (device const ushort*)(pl + 128 + 4 * li16);
        const uint ha = hp[0], hb = hp[1];
        const uint h0 = ha & 0xFFu, h1 = ha >> 8, h2 = hb & 0xFFu, h3 = hb >> 8;
        float s = fma(float(u0 & 0x000Fu), x0.x, fma(float(u0 & 0x00F0u), x0.y, fma(float(u0 & 0x0F00u), x0.z, float(u0 & 0xF000u) * x0.w)));
        s = fma(float(u1 & 0x000Fu), x1.x, fma(float(u1 & 0x00F0u), x1.y, fma(float(u1 & 0x0F00u), x1.z, fma(float(u1 & 0xF000u), x1.w, s))));
        s = fma(float(u2 & 0x000Fu), x2.x, fma(float(u2 & 0x00F0u), x2.y, fma(float(u2 & 0x0F00u), x2.z, fma(float(u2 & 0xF000u), x2.w, s))));
        s = fma(float(u3 & 0x000Fu), x3.x, fma(float(u3 & 0x00F0u), x3.y, fma(float(u3 & 0x0F00u), x3.z, fma(float(u3 & 0xF000u), x3.w, s))));
        s = fma(float(h0 & 0x03u), f04.x, fma(float(h0 & 0x0Cu), f04.y, fma(float(h0 & 0x30u), f04.z, fma(float(h0 & 0xC0u), f04.w, s))));
        s = fma(float(h1 & 0x03u), f14.x, fma(float(h1 & 0x0Cu), f14.y, fma(float(h1 & 0x30u), f14.z, fma(float(h1 & 0xC0u), f14.w, s))));
        s = fma(float(h2 & 0x03u), f24.x, fma(float(h2 & 0x0Cu), f24.y, fma(float(h2 & 0x30u), f24.z, fma(float(h2 & 0xC0u), f24.w, s))));
        s = fma(float(h3 & 0x03u), f34.x, fma(float(h3 & 0x0Cu), f34.y, fma(float(h3 & 0x30u), f34.z, fma(float(h3 & 0xC0u), f34.w, s))));
        return fma(-31.5f, sx, s);
    }
    if (CODE == 8) {
        device const ushort* p = (device const ushort*)(pl + 16 * li16);
        const char2 c0 = as_type<char2>(p[0]), c1 = as_type<char2>(p[1]);
        const char2 c2 = as_type<char2>(p[2]), c3 = as_type<char2>(p[3]);
        const char2 c4 = as_type<char2>(p[4]), c5 = as_type<char2>(p[5]);
        const char2 c6 = as_type<char2>(p[6]), c7 = as_type<char2>(p[7]);
        const float4 w0 = float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y));
        const float4 w1 = float4(float(c2.x), float(c2.y), float(c3.x), float(c3.y));
        const float4 w2 = float4(float(c4.x), float(c4.y), float(c5.x), float(c5.y));
        const float4 w3 = float4(float(c6.x), float(c6.y), float(c7.x), float(c7.y));
        return (dot(w0, f0) + dot(w1, f1)) + (dot(w2, f2) + dot(w3, f3));
    }
    device const ushort* pp = (device const ushort*)(pl + 4 * li16);
    const uint pr0 = pp[0], pr1 = pp[1];
    const uint idx0 = pr0 & 255u, sg0 = pr0 >> 8;
    const uint idx1 = pr1 & 255u, sg1 = pr1 >> 8;
    const float4 s0 = float4((sg0 & 1u) ? -f0.x : f0.x, (sg0 & 2u) ? -f0.y : f0.y, (sg0 & 4u) ? -f0.z : f0.z, (sg0 & 8u) ? -f0.w : f0.w);
    const float4 s1 = float4((sg0 & 16u) ? -f1.x : f1.x, (sg0 & 32u) ? -f1.y : f1.y, (sg0 & 64u) ? -f1.z : f1.z, (sg0 & 128u) ? -f1.w : f1.w);
    const float4 s2 = float4((sg1 & 1u) ? -f2.x : f2.x, (sg1 & 2u) ? -f2.y : f2.y, (sg1 & 4u) ? -f2.z : f2.z, (sg1 & 8u) ? -f2.w : f2.w);
    const float4 s3 = float4((sg1 & 16u) ? -f3.x : f3.x, (sg1 & 32u) ? -f3.y : f3.y, (sg1 & 64u) ? -f3.z : f3.z, (sg1 & 128u) ? -f3.w : f3.w);
    const uchar4 m0 = as_type<uchar4>(e8tab[2 * idx0]);
    const uchar4 m1 = as_type<uchar4>(e8tab[2 * idx0 + 1]);
    const uchar4 m2 = as_type<uchar4>(e8tab[2 * idx1]);
    const uchar4 m3 = as_type<uchar4>(e8tab[2 * idx1 + 1]);
    return (dot(float4(m0), s0) + dot(float4(m1), s1)) + (dot(float4(m2), s2) + dot(float4(m3), s3));
}

template <int CODE>
static inline void sk_dot2_lpr8_f32(device const uchar* r0p, device const uchar* r1p, int nsb,
                                    device const float* x, uint li, int b0A, int r0A, int b0B, int r0B,
                                    threadgroup const ushort* ttab, threadgroup const uint* e8tab,
                                    thread float& a0, thread float& a1) {
    const int g = int(li >> 1);
    constexpr int SBB = sk_sb_bytes(CODE);
    const float4 sc = (CODE == 4 || CODE == 5 || CODE == 6) ? float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f)
                                                            : float4(1.0f, 0.25f, 0.0625f, 0.015625f);
    const float4 hsc = (CODE == 3) ? float4(4.0f)
                     : (CODE == 5) ? float4(16.0f)
                     : (CODE == 6) ? float4(16.0f, 4.0f, 1.0f, 0.25f)
                                   : float4(0.0f);
    a0 = 0.0f; a1 = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* b0p = r0p + sb * SBB;
        device const uchar* b1p = r1p + sb * SBB;
        const float e0 = sk_eff(b0p, g), e1 = sk_eff(b1p, g);
        device const float4* fp = (device const float4*)(x + sb * 256 + int(li) * 32);
        const float4 f0 = fp[0], f1 = fp[1], f2 = fp[2], f3 = fp[3];
        const float sxA = (CODE == 7 || CODE == 8) ? 0.0f : (((f0.x + f0.y) + (f0.z + f0.w)) + ((f1.x + f1.y) + (f1.z + f1.w)))
                                                          + (((f2.x + f2.y) + (f2.z + f2.w)) + ((f3.x + f3.y) + (f3.z + f3.w)));
        const float4 x0 = f0 * sc, x1 = f1 * sc, x2 = f2 * sc, x3 = f3 * sc;
        const float4 f04 = (CODE == 3 || CODE == 5 || CODE == 6) ? f0 * hsc : float4(0.0f);
        const float4 f14 = (CODE == 3 || CODE == 5 || CODE == 6) ? f1 * hsc : float4(0.0f);
        const float4 f24 = (CODE == 3 || CODE == 5 || CODE == 6) ? f2 * hsc : float4(0.0f);
        const float4 f34 = (CODE == 3 || CODE == 5 || CODE == 6) ? f3 * hsc : float4(0.0f);
        const float s0A = sk_sb16_raw_f32<CODE>(b0p + 6, 2 * li, b0A, r0A, ttab, e8tab, f0, f1, f2, f3, x0, x1, x2, x3, f04, f14, f24, f34, sxA);
        const float s1A = sk_sb16_raw_f32<CODE>(b1p + 6, 2 * li, b0A, r0A, ttab, e8tab, f0, f1, f2, f3, x0, x1, x2, x3, f04, f14, f24, f34, sxA);
        const float4 g0 = fp[4], g1 = fp[5], g2 = fp[6], g3 = fp[7];
        const float sxB = (CODE == 7 || CODE == 8) ? 0.0f : (((g0.x + g0.y) + (g0.z + g0.w)) + ((g1.x + g1.y) + (g1.z + g1.w)))
                                                          + (((g2.x + g2.y) + (g2.z + g2.w)) + ((g3.x + g3.y) + (g3.z + g3.w)));
        const float4 y0 = g0 * sc, y1 = g1 * sc, y2 = g2 * sc, y3 = g3 * sc;
        const float4 g04 = (CODE == 3 || CODE == 5 || CODE == 6) ? g0 * hsc : float4(0.0f);
        const float4 g14 = (CODE == 3 || CODE == 5 || CODE == 6) ? g1 * hsc : float4(0.0f);
        const float4 g24 = (CODE == 3 || CODE == 5 || CODE == 6) ? g2 * hsc : float4(0.0f);
        const float4 g34 = (CODE == 3 || CODE == 5 || CODE == 6) ? g3 * hsc : float4(0.0f);
        const float s0B = sk_sb16_raw_f32<CODE>(b0p + 6, 2 * li + 1, b0B, r0B, ttab, e8tab, g0, g1, g2, g3, y0, y1, y2, y3, g04, g14, g24, g34, sxB);
        const float s1B = sk_sb16_raw_f32<CODE>(b1p + 6, 2 * li + 1, b0B, r0B, ttab, e8tab, g0, g1, g2, g3, y0, y1, y2, y3, g04, g14, g24, g34, sxB);
        a0 = fma(e0, s0A + s0B, a0);
        a1 = fma(e1, s1A + s1B, a1);
    }
}

static inline void sk_dot2_lpr8_rt4(int code, device const uchar* r0p, device const uchar* r1p, int nsb,
                                    device const float* x, uint li, int b0A, int r0A, int b0B, int r0B,
                                    threadgroup const ushort* ttab, threadgroup const uint* e8tab,
                                    thread float& a0, thread float& a1) {
    if (code == 1) sk_dot2_lpr8_f32<1>(r0p, r1p, nsb, x, li, b0A, r0A, b0B, r0B, ttab, e8tab, a0, a1);
    else if (code == 3) sk_dot2_lpr8_f32<3>(r0p, r1p, nsb, x, li, b0A, r0A, b0B, r0B, ttab, e8tab, a0, a1);
    else if (code == 4) sk_dot2_lpr8_f32<4>(r0p, r1p, nsb, x, li, b0A, r0A, b0B, r0B, ttab, e8tab, a0, a1);
    else sk_dot2_lpr8_f32<7>(r0p, r1p, nsb, x, li, b0A, r0A, b0B, r0B, ttab, e8tab, a0, a1);
}


// V6 LPR=8 NR=2 W_gu: 2x x reuse per quarter-SG, grid (n_ff / 16, P) = (32, 8) = 256 TGs, tg=128.
kernel void q4m_moe_gu_v6_lpr8_nr2(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                                   device const int* ids [[buffer(2)]], device const float* xr [[buffer(3)]],
                                   device float* act [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                                   uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint e8tab[512];
    threadgroup ushort* ttab = (threadgroup ushort*)e8tab;
    const int p = int(gid.y), token = p / a.topk;
    const SxDesc d = desc[a.layer_base + ids[p]];
    if (d.gu_code == 1) {
        ttab[tid] = TRIT5_PACKED[tid];
        ttab[tid + 128] = TRIT5_PACKED[tid + 128];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (d.gu_code == 7) {
        for (uint i = tid; i < 512; i += 128)
            e8tab[i] = uint(E8P_TAB[4 * i]) | (uint(E8P_TAB[4 * i + 1]) << 8) | (uint(E8P_TAB[4 * i + 2]) << 16) | (uint(E8P_TAB[4 * i + 3]) << 24);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const int n_embd = a.n_embd, nsb = n_embd >> 8;
    device const float* xt = xr + (ulong)token * n_embd;
    const uint sg = tid >> 5, lane = tid & 31, qtr = lane >> 3, li = lane & 7;
    const int idxA = int(li) * 32, b0A = idxA / 5, r0A = idxA - b0A * 5;
    const int idxB = idxA + 16, b0B = idxB / 5, r0B = idxB - b0B * 5;
    const ulong row_b = (ulong)nsb * sk_sb_rt(d.gu_code);
    const int r0i = int(gid.x) * 16 + int(sg) * 4 + int(qtr >> 1) * 2;
    const bool is_up = (qtr & 1u) != 0u;
    device const uchar* rp0 = sec4 + d.off + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0) + (ulong)(is_up ? (a.n_ff + r0i) : r0i) * row_b;
    device const half* sxd = (device const half*)(sec4 + d.off);
    float a0, a1;
    sk_dot2_lpr8_rt4(d.gu_code, rp0, rp0 + row_b, nsb, xt, li, b0A, r0A, b0B, r0B, ttab, e8tab, a0, a1);
    a0 = q4m_sum8(a0); a1 = q4m_sum8(a1);
    const float au0 = simd_shuffle_xor(a0, ushort(8));
    const float au1 = simd_shuffle_xor(a1, ushort(8));
    if (li == 0 && !is_up) {
        act[(ulong)p * a.n_ff + r0i]     = (a0 / (1.0f + exp(-a0))) * au0 / (a.sxd ? float(sxd[r0i]) : 1.0f);
        act[(ulong)p * a.n_ff + r0i + 1] = (a1 / (1.0f + exp(-a1))) * au1 / (a.sxd ? float(sxd[r0i + 1]) : 1.0f);
    }
}


// V6 LPR=8 NR=2 W_dn: 8 rows/SG = 32 rows/TG, grid (n_embd / 32, n_tok) = (64, 1), tg=128, 2x x reuse!
kernel void q4m_moe_dn_v6_lpr8_nr2(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                                   device const int* ids [[buffer(2)]], device const float* wts [[buffer(3)]],
                                   device const float* act [[buffer(4)]], device const float* ysh [[buffer(5)]],
                                   device const float* sg_in [[buffer(6)]], device float* bo [[buffer(7)]],
                                   constant SxArgs& a [[buffer(8)]],
                                   uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint e8tab[512];
    threadgroup ushort ttab[256];
    const int t = int(gid.y);
    const int n_ff = a.n_ff, nsb = n_ff >> 8;
    bool need_trit = false, need_e8 = false;
    for (int k = 0; k < a.topk; ++k) {
        const int c = desc[a.layer_base + ids[t * a.topk + k]].dn_code;
        if (c == 1) need_trit = true;
        else if (c == 7) need_e8 = true;
    }
    if (need_trit) {
        ttab[tid] = TRIT5_PACKED[tid];
        ttab[tid + 128] = TRIT5_PACKED[tid + 128];
    }
    if (need_e8) {
        for (uint i = tid; i < 512; i += 128)
            e8tab[i] = uint(E8P_TAB[4 * i]) | (uint(E8P_TAB[4 * i + 1]) << 8) | (uint(E8P_TAB[4 * i + 2]) << 16) | (uint(E8P_TAB[4 * i + 3]) << 24);
    }
    if (need_trit || need_e8) threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sg = tid >> 5, lane = tid & 31, qtr = lane >> 3, li = lane & 7;
    const int row0 = int(gid.x) * 32 + int(sg) * 8 + int(qtr) * 2;
    if (row0 >= a.n_embd) return;
    const int idxA = int(li) * 32, b0A = idxA / 5, r0A = idxA - b0A * 5;
    const int idxB = idxA + 16, b0B = idxB / 5, r0B = idxB - b0B * 5;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (int k = 0; k < a.topk; ++k) {
        const int p = t * a.topk + k;
        const SxDesc d = desc[a.layer_base + ids[p]];
        const ulong row_b = (ulong)nsb * sk_sb_rt(d.dn_code);
        device const uchar* r0p = sec4 + d.off + (ulong)d.dn_off + (ulong)row0 * row_b;
        float a0, a1;
        sk_dot2_lpr8_rt4(d.dn_code, r0p, r0p + row_b, nsb, act + (ulong)p * n_ff, li, b0A, r0A, b0B, r0B, ttab, e8tab, a0, a1);
        const float w = wts[p];
        tot0 = fma(w, a0, tot0);
        tot1 = fma(w, a1, tot1);
    }
    tot0 = q4m_sum8(tot0);
    tot1 = q4m_sum8(tot1);
    if (li == 0) {
        const float gs = 1.0f / (1.0f + exp(-sg_in[t]));
        const ulong base = (ulong)t * a.n_embd + (ulong)row0;
        bo[base]     = fma(gs, ysh[base], tot0);
        bo[base + 1] = fma(gs, ysh[base + 1], tot1);
    }
}

static inline void sk_dot2_lpr8_bal5(int code, device const uchar* r0p, device const uchar* r1p, int nsb,
                                     device const float* x, uint li, thread float& a0, thread float& a1) {
    if (code == 4) sk_dot2_lpr8_f32<4>(r0p, r1p, nsb, x, li, 0, 0, 0, 0, nullptr, nullptr, a0, a1);
    else if (code == 5) sk_dot2_lpr8_f32<5>(r0p, r1p, nsb, x, li, 0, 0, 0, 0, nullptr, nullptr, a0, a1);
    else if (code == 3) sk_dot2_lpr8_f32<3>(r0p, r1p, nsb, x, li, 0, 0, 0, 0, nullptr, nullptr, a0, a1);
    else if (code == 6) sk_dot2_lpr8_f32<6>(r0p, r1p, nsb, x, li, 0, 0, 0, 0, nullptr, nullptr, a0, a1);
    else sk_dot2_lpr8_f32<8>(r0p, r1p, nsb, x, li, 0, 0, 0, 0, nullptr, nullptr, a0, a1);
}

// Balanced-tier ({3,4,5,6,8}) V6 LPR=8 NR=2 W_gu: ZERO threadgroup SRAM, ZERO barriers, 100% exact FP32!
// grid (n_ff / 16, P) = (32, P), tg = 128.
kernel void q4m_moe_gu_v6_bal5(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                               device const int* ids [[buffer(2)]], device const float* xr [[buffer(3)]],
                               device float* act [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                               uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int p = int(gid.y), token = p / a.topk;
    const SxDesc d = desc[a.layer_base + ids[p]];
    const int n_embd = a.n_embd, nsb = n_embd >> 8;
    device const float* xt = xr + (ulong)token * n_embd;
    const uint sg = tid >> 5, lane = tid & 31, qtr = lane >> 3, li = lane & 7;
    const ulong row_b = (ulong)nsb * sk_sb_rt(d.gu_code);
    const int r0i = int(gid.x) * 16 + int(sg) * 4 + int(qtr >> 1) * 2;
    const bool is_up = (qtr & 1u) != 0u;
    device const uchar* rp0 = sec4 + d.off + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0) + (ulong)(is_up ? (a.n_ff + r0i) : r0i) * row_b;
    device const half* sxd = (device const half*)(sec4 + d.off);
    float a0, a1;
    sk_dot2_lpr8_bal5(d.gu_code, rp0, rp0 + row_b, nsb, xt, li, a0, a1);
    a0 = q4m_sum8(a0); a1 = q4m_sum8(a1);
    const float au0 = simd_shuffle_xor(a0, ushort(8));
    const float au1 = simd_shuffle_xor(a1, ushort(8));
    if (li == 0 && !is_up) {
        act[(ulong)p * a.n_ff + r0i]     = (a0 / (1.0f + exp(-a0))) * au0 / (a.sxd ? float(sxd[r0i]) : 1.0f);
        act[(ulong)p * a.n_ff + r0i + 1] = (a1 / (1.0f + exp(-a1))) * au1 / (a.sxd ? float(sxd[r0i + 1]) : 1.0f);
    }
}

// Balanced-tier ({3,4,5,6,8}) V6 LPR=8 NR=2 W_dn: ZERO threadgroup SRAM, ZERO barriers, 100% exact FP32!
// grid (n_embd / 32, n_tok) = (64, n_tok), tg = 128.
kernel void q4m_moe_dn_v6_bal5(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                               device const int* ids [[buffer(2)]], device const float* wts [[buffer(3)]],
                               device const float* act [[buffer(4)]], device const float* ysh [[buffer(5)]],
                               device const float* sg_in [[buffer(6)]], device float* bo [[buffer(7)]],
                               constant SxArgs& a [[buffer(8)]],
                               uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int t = int(gid.y);
    const int n_ff = a.n_ff, nsb = n_ff >> 8;
    const uint sg = tid >> 5, lane = tid & 31, qtr = lane >> 3, li = lane & 7;
    const int row0 = int(gid.x) * 32 + int(sg) * 8 + int(qtr) * 2;
    if (row0 >= a.n_embd) return;
    float tot0 = 0.0f, tot1 = 0.0f;
    for (int k = 0; k < a.topk; ++k) {
        const int p = t * a.topk + k;
        const SxDesc d = desc[a.layer_base + ids[p]];
        const ulong row_b = (ulong)nsb * sk_sb_rt(d.dn_code);
        device const uchar* r0p = sec4 + d.off + (ulong)d.dn_off + (ulong)row0 * row_b;
        float a0, a1;
        sk_dot2_lpr8_bal5(d.dn_code, r0p, r0p + row_b, nsb, act + (ulong)p * n_ff, li, a0, a1);
        const float w = wts[p];
        tot0 = fma(w, a0, tot0);
        tot1 = fma(w, a1, tot1);
    }
    tot0 = q4m_sum8(tot0);
    tot1 = q4m_sum8(tot1);
    if (li == 0) {
        const float gs = 1.0f / (1.0f + exp(-sg_in[t]));
        const ulong base = (ulong)t * a.n_embd + (ulong)row0;
        bo[base]     = fma(gs, ysh[base], tot0);
        bo[base + 1] = fma(gs, ysh[base + 1], tot1);
    }
}


// y[t][d] = sum_k w[t][k] * ye[t * topk + k][d] (the routed experts' weighted sum of a prompt chunk; the shared expert is added by the caller); one thread per element
kernel void q4m_wsum(device const float* ye [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]], constant SxArgs& a [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    const uint t = gid / a.n_embd, d = gid % a.n_embd;
    if (int(t) >= a.n_tok) return;
    float s = 0.0f;
    for (int k = 0; k < a.topk; ++k) s += w[t * a.topk + k] * ye[((ulong)t * a.topk + k) * a.n_embd + d];
    y[gid] = s;
}

// ---------------------------------------------------------------------------------------------------------------------------------
// Pairs grouped by expert (prompt chunks, and decode windows of several tokens): the weights of an expert are decoded once per superblock and
// dotted with up to 8 of the expert's pairs at a time.
//   sxg buffer (ints): [0, 256) counts, [256, 513) offsets (exclusive scan, 257 entries), [520, 776) cursors, [776, ...) order (pair indices by expert)
constant int SXG_CNT = 0, SXG_OFF = 256, SXG_CUR = 520, SXG_ORD = 776, SXG_ACT = 1024, SXG_IND = 1280;

kernel void q4m_g_clear(device int* g [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    if (i < 776) g[i] = 0;
}
// ids[p] are experts of this layer (0 .. 255); one thread per pair
kernel void q4m_g_hist(device const int* ids [[buffer(0)]], device atomic_int* g [[buffer(1)]], constant SxArgs& a [[buffer(2)]], uint p [[thread_position_in_grid]]) {
    if (int(p) >= a.n_tok * a.topk) return;
    atomic_fetch_add_explicit(&g[SXG_CNT + ids[p]], 1, memory_order_relaxed);
}
// exclusive scan of the 256 counts by one 256-thread group
kernel void q4m_g_scan(device int* g [[buffer(0)]], uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int part[8];
    const int c = g[SXG_CNT + tid];
    const int inc = simd_prefix_inclusive_sum(c);
    if (lane == 31) part[sg] = inc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int base = 0;
    for (int i = 0; i < int(sg); ++i) base += part[i];
    g[SXG_OFF + tid] = base + inc - c;
    if (tid == 255) g[SXG_OFF + 256] = base + inc;
}
// exclusive scan + active-expert compaction + indirect dispatch args (decode sxg_ buffer, 1296 ints)
kernel void q4m_g_scan_act(device int* g [[buffer(0)]], constant SxArgs& a [[buffer(1)]],
                           uint tid [[thread_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup int part[8];
    threadgroup int apart[8];
    const int c = g[SXG_CNT + tid];
    const int act = c > 0 ? 1 : 0;
    const int inc = simd_prefix_inclusive_sum(c);
    const int ainc = simd_prefix_inclusive_sum(act);
    if (lane == 31) { part[sg] = inc; apart[sg] = ainc; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int base = 0, abase = 0;
    for (int i = 0; i < int(sg); ++i) { base += part[i]; abase += apart[i]; }
    g[SXG_OFF + tid] = base + inc - c;
    if (act != 0) g[SXG_ACT + abase + ainc - 1] = int(tid);
    if (tid == 255) {
        const int n_act = abase + ainc;
        g[SXG_OFF + 256] = base + inc;
        g[SXG_IND + 0] = a.n_ff / 8;
        g[SXG_IND + 1] = n_act;
        g[SXG_IND + 2] = 1;
        g[SXG_IND + 3] = a.n_embd / 16;
        g[SXG_IND + 4] = n_act;
        g[SXG_IND + 5] = 1;
    }
}
kernel void q4m_g_scatter(device const int* ids [[buffer(0)]], device atomic_int* g [[buffer(1)]], constant SxArgs& a [[buffer(2)]], uint p [[thread_position_in_grid]]) {
    if (int(p) >= a.n_tok * a.topk) return;
    const int e = ids[p];
    const int pos = atomic_fetch_add_explicit(&g[SXG_CUR + e], 1, memory_order_relaxed);
    const int base = atomic_load_explicit(&g[SXG_OFF + e], memory_order_relaxed);
    atomic_store_explicit(&g[SXG_ORD + base + pos], int(p), memory_order_relaxed);
}

// ---- Compacted Bit-Exact Grouped Multi-Token Balanced-tier ({3,4,5,6,8}) V6 LPR=8 MoE Verify Kernels ----
// For speculative verify windows (T = 2..8): dispatched indirectly over ONLY active experts (n_act ~ 22 vs 256!),
// reads each active expert's packed weight bytes ONCE per superblock half into registers, and runs the EXACT
// BIT-IDENTICAL FMA sequence of sk_sb16_raw_f32 across all n routed tokens (0-ULP T-invariant parity!).
template <int CODE>
static inline void sk_dot_lpr8_g_f32(device const uchar* rp, int nsb, device const float* x, int K,
                                     thread const int* xi, int n, uint li, thread float* acc) {
    const int g = int(li >> 1);
    constexpr int SBB = sk_sb_bytes(CODE);
    const float4 sc = (CODE == 4 || CODE == 5 || CODE == 6) ? float4(1.0f, 0.0625f, 0.00390625f, 0.000244140625f)
                                                            : float4(1.0f, 0.25f, 0.0625f, 0.015625f);
    const float4 hsc = (CODE == 3) ? float4(4.0f)
                     : (CODE == 5) ? float4(16.0f)
                     : (CODE == 6) ? float4(16.0f, 4.0f, 1.0f, 0.25f)
                                   : float4(0.0f);
    for (int i = 0; i < n; ++i) acc[i] = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* bp = rp + sb * SBB;
        const float eff = sk_eff(bp, g);
        device const uchar* pl = bp + 6;
        const int xoff = sb * 256 + int(li) * 32;
        float sA[4];
        if (CODE == 3) {
            device const ushort* up = (device const ushort*)(pl + 8 * li);
            const uint ua = up[0], ub = up[1];
            const uint hb = *(device const ushort*)(pl + 64 + 4 * li);
            const uint u0 = ua & 0xFFu, u1 = ua >> 8, u2 = ub & 0xFFu, u3 = ub >> 8;
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[0]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0 & 0x03u), x0.x, fma(float(u0 & 0x0Cu), x0.y, fma(float(u0 & 0x30u), x0.z, float(u0 & 0xC0u) * x0.w))); }
                { const float4 f1 = fp[1]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1 & 0x03u), x1.x, fma(float(u1 & 0x0Cu), x1.y, fma(float(u1 & 0x30u), x1.z, fma(float(u1 & 0xC0u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[2]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2 & 0x03u), x2.x, fma(float(u2 & 0x0Cu), x2.y, fma(float(u2 & 0x30u), x2.z, fma(float(u2 & 0xC0u), x2.w, s)))); }
                { const float4 f3 = fp[3]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3 & 0x03u), x3.x, fma(float(u3 & 0x0Cu), x3.y, fma(float(u3 & 0x30u), x3.z, fma(float(u3 & 0xC0u), x3.w, s)))); }
                sx += sx2;
                { const float4 f04 = fp[0] * hsc; if (hb & 1u) s += f04.x; if (hb & 2u) s += f04.y; if (hb & 4u) s += f04.z; if (hb & 8u) s += f04.w; }
                { const float4 f14 = fp[1] * hsc; if (hb & 16u) s += f14.x; if (hb & 32u) s += f14.y; if (hb & 64u) s += f14.z; if (hb & 128u) s += f14.w; }
                { const float4 f24 = fp[2] * hsc; if (hb & 256u) s += f24.x; if (hb & 512u) s += f24.y; if (hb & 1024u) s += f24.z; if (hb & 2048u) s += f24.w; }
                { const float4 f34 = fp[3] * hsc; if (hb & 4096u) s += f34.x; if (hb & 8192u) s += f34.y; if (hb & 16384u) s += f34.z; if (hb & 32768u) s += f34.w; }
                sA[i] = fma(-3.5f, sx, s);
            }
            const uint uaB = up[2], ubB = up[3];
            const uint hbB = *(device const ushort*)(pl + 64 + 4 * li + 2);
            const uint u0B = uaB & 0xFFu, u1B = uaB >> 8, u2B = ubB & 0xFFu, u3B = ubB >> 8;
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[4]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0B & 0x03u), x0.x, fma(float(u0B & 0x0Cu), x0.y, fma(float(u0B & 0x30u), x0.z, float(u0B & 0xC0u) * x0.w))); }
                { const float4 f1 = fp[5]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1B & 0x03u), x1.x, fma(float(u1B & 0x0Cu), x1.y, fma(float(u1B & 0x30u), x1.z, fma(float(u1B & 0xC0u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[6]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2B & 0x03u), x2.x, fma(float(u2B & 0x0Cu), x2.y, fma(float(u2B & 0x30u), x2.z, fma(float(u2B & 0xC0u), x2.w, s)))); }
                { const float4 f3 = fp[7]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3B & 0x03u), x3.x, fma(float(u3B & 0x0Cu), x3.y, fma(float(u3B & 0x30u), x3.z, fma(float(u3B & 0xC0u), x3.w, s)))); }
                sx += sx2;
                { const float4 f04 = fp[4] * hsc; if (hbB & 1u) s += f04.x; if (hbB & 2u) s += f04.y; if (hbB & 4u) s += f04.z; if (hbB & 8u) s += f04.w; }
                { const float4 f14 = fp[5] * hsc; if (hbB & 16u) s += f14.x; if (hbB & 32u) s += f14.y; if (hbB & 64u) s += f14.z; if (hbB & 128u) s += f14.w; }
                { const float4 f24 = fp[6] * hsc; if (hbB & 256u) s += f24.x; if (hbB & 512u) s += f24.y; if (hbB & 1024u) s += f24.z; if (hbB & 2048u) s += f24.w; }
                { const float4 f34 = fp[7] * hsc; if (hbB & 4096u) s += f34.x; if (hbB & 8192u) s += f34.y; if (hbB & 16384u) s += f34.z; if (hbB & 32768u) s += f34.w; }
                acc[i] = fma(eff, sA[i] + fma(-3.5f, sx, s), acc[i]);
            }
        } else if (CODE == 4) {
            device const ushort* p = (device const ushort*)(pl + 16 * li);
            const uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[0]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0 & 0x000Fu), x0.x, fma(float(u0 & 0x00F0u), x0.y, fma(float(u0 & 0x0F00u), x0.z, float(u0 & 0xF000u) * x0.w))); }
                { const float4 f1 = fp[1]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1 & 0x000Fu), x1.x, fma(float(u1 & 0x00F0u), x1.y, fma(float(u1 & 0x0F00u), x1.z, fma(float(u1 & 0xF000u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[2]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2 & 0x000Fu), x2.x, fma(float(u2 & 0x00F0u), x2.y, fma(float(u2 & 0x0F00u), x2.z, fma(float(u2 & 0xF000u), x2.w, s)))); }
                { const float4 f3 = fp[3]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3 & 0x000Fu), x3.x, fma(float(u3 & 0x00F0u), x3.y, fma(float(u3 & 0x0F00u), x3.z, fma(float(u3 & 0xF000u), x3.w, s)))); }
                sA[i] = fma(-7.5f, sx + sx2, s);
            }
            const uint u0B = p[4], u1B = p[5], u2B = p[6], u3B = p[7];
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[4]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0B & 0x000Fu), x0.x, fma(float(u0B & 0x00F0u), x0.y, fma(float(u0B & 0x0F00u), x0.z, float(u0B & 0xF000u) * x0.w))); }
                { const float4 f1 = fp[5]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1B & 0x000Fu), x1.x, fma(float(u1B & 0x00F0u), x1.y, fma(float(u1B & 0x0F00u), x1.z, fma(float(u1B & 0xF000u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[6]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2B & 0x000Fu), x2.x, fma(float(u2B & 0x00F0u), x2.y, fma(float(u2B & 0x0F00u), x2.z, fma(float(u2B & 0xF000u), x2.w, s)))); }
                { const float4 f3 = fp[7]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3B & 0x000Fu), x3.x, fma(float(u3B & 0x00F0u), x3.y, fma(float(u3B & 0x0F00u), x3.z, fma(float(u3B & 0xF000u), x3.w, s)))); }
                acc[i] = fma(eff, sA[i] + fma(-7.5f, sx + sx2, s), acc[i]);
            }
        } else if (CODE == 5) {
            device const ushort* p = (device const ushort*)(pl + 16 * li);
            const uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
            const uint hb = *(device const ushort*)(pl + 128 + 4 * li);
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[0]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0 & 0x000Fu), x0.x, fma(float(u0 & 0x00F0u), x0.y, fma(float(u0 & 0x0F00u), x0.z, float(u0 & 0xF000u) * x0.w))); }
                { const float4 f1 = fp[1]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1 & 0x000Fu), x1.x, fma(float(u1 & 0x00F0u), x1.y, fma(float(u1 & 0x0F00u), x1.z, fma(float(u1 & 0xF000u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[2]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2 & 0x000Fu), x2.x, fma(float(u2 & 0x00F0u), x2.y, fma(float(u2 & 0x0F00u), x2.z, fma(float(u2 & 0xF000u), x2.w, s)))); }
                { const float4 f3 = fp[3]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3 & 0x000Fu), x3.x, fma(float(u3 & 0x00F0u), x3.y, fma(float(u3 & 0x0F00u), x3.z, fma(float(u3 & 0xF000u), x3.w, s)))); }
                sx += sx2;
                { const float4 f04 = fp[0] * hsc; if (hb & 1u) s += f04.x; if (hb & 2u) s += f04.y; if (hb & 4u) s += f04.z; if (hb & 8u) s += f04.w; }
                { const float4 f14 = fp[1] * hsc; if (hb & 16u) s += f14.x; if (hb & 32u) s += f14.y; if (hb & 64u) s += f14.z; if (hb & 128u) s += f14.w; }
                { const float4 f24 = fp[2] * hsc; if (hb & 256u) s += f24.x; if (hb & 512u) s += f24.y; if (hb & 1024u) s += f24.z; if (hb & 2048u) s += f24.w; }
                { const float4 f34 = fp[3] * hsc; if (hb & 4096u) s += f34.x; if (hb & 8192u) s += f34.y; if (hb & 16384u) s += f34.z; if (hb & 32768u) s += f34.w; }
                sA[i] = fma(-15.5f, sx, s);
            }
            const uint u0B = p[4], u1B = p[5], u2B = p[6], u3B = p[7];
            const uint hbB = *(device const ushort*)(pl + 128 + 4 * li + 2);
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[4]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0B & 0x000Fu), x0.x, fma(float(u0B & 0x00F0u), x0.y, fma(float(u0B & 0x0F00u), x0.z, float(u0B & 0xF000u) * x0.w))); }
                { const float4 f1 = fp[5]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1B & 0x000Fu), x1.x, fma(float(u1B & 0x00F0u), x1.y, fma(float(u1B & 0x0F00u), x1.z, fma(float(u1B & 0xF000u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[6]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2B & 0x000Fu), x2.x, fma(float(u2B & 0x00F0u), x2.y, fma(float(u2B & 0x0F00u), x2.z, fma(float(u2B & 0xF000u), x2.w, s)))); }
                { const float4 f3 = fp[7]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3B & 0x000Fu), x3.x, fma(float(u3B & 0x00F0u), x3.y, fma(float(u3B & 0x0F00u), x3.z, fma(float(u3B & 0xF000u), x3.w, s)))); }
                sx += sx2;
                { const float4 f04 = fp[4] * hsc; if (hbB & 1u) s += f04.x; if (hbB & 2u) s += f04.y; if (hbB & 4u) s += f04.z; if (hbB & 8u) s += f04.w; }
                { const float4 f14 = fp[5] * hsc; if (hbB & 16u) s += f14.x; if (hbB & 32u) s += f14.y; if (hbB & 64u) s += f14.z; if (hbB & 128u) s += f14.w; }
                { const float4 f24 = fp[6] * hsc; if (hbB & 256u) s += f24.x; if (hbB & 512u) s += f24.y; if (hbB & 1024u) s += f24.z; if (hbB & 2048u) s += f24.w; }
                { const float4 f34 = fp[7] * hsc; if (hbB & 4096u) s += f34.x; if (hbB & 8192u) s += f34.y; if (hbB & 16384u) s += f34.z; if (hbB & 32768u) s += f34.w; }
                acc[i] = fma(eff, sA[i] + fma(-15.5f, sx, s), acc[i]);
            }
        } else if (CODE == 6) {
            device const ushort* p = (device const ushort*)(pl + 16 * li);
            const uint u0 = p[0], u1 = p[1], u2 = p[2], u3 = p[3];
            device const ushort* hp = (device const ushort*)(pl + 128 + 8 * li);
            const uint ha = hp[0], hb = hp[1];
            const uint h0 = ha & 0xFFu, h1 = ha >> 8, h2 = hb & 0xFFu, h3 = hb >> 8;
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[0]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0 & 0x000Fu), x0.x, fma(float(u0 & 0x00F0u), x0.y, fma(float(u0 & 0x0F00u), x0.z, float(u0 & 0xF000u) * x0.w))); }
                { const float4 f1 = fp[1]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1 & 0x000Fu), x1.x, fma(float(u1 & 0x00F0u), x1.y, fma(float(u1 & 0x0F00u), x1.z, fma(float(u1 & 0xF000u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[2]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2 & 0x000Fu), x2.x, fma(float(u2 & 0x00F0u), x2.y, fma(float(u2 & 0x0F00u), x2.z, fma(float(u2 & 0xF000u), x2.w, s)))); }
                { const float4 f3 = fp[3]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3 & 0x000Fu), x3.x, fma(float(u3 & 0x00F0u), x3.y, fma(float(u3 & 0x0F00u), x3.z, fma(float(u3 & 0xF000u), x3.w, s)))); }
                sx += sx2;
                { const float4 f04 = fp[0] * hsc; s = fma(float(h0 & 0x03u), f04.x, fma(float(h0 & 0x0Cu), f04.y, fma(float(h0 & 0x30u), f04.z, fma(float(h0 & 0xC0u), f04.w, s)))); }
                { const float4 f14 = fp[1] * hsc; s = fma(float(h1 & 0x03u), f14.x, fma(float(h1 & 0x0Cu), f14.y, fma(float(h1 & 0x30u), f14.z, fma(float(h1 & 0xC0u), f14.w, s)))); }
                { const float4 f24 = fp[2] * hsc; s = fma(float(h2 & 0x03u), f24.x, fma(float(h2 & 0x0Cu), f24.y, fma(float(h2 & 0x30u), f24.z, fma(float(h2 & 0xC0u), f24.w, s)))); }
                { const float4 f34 = fp[3] * hsc; s = fma(float(h3 & 0x03u), f34.x, fma(float(h3 & 0x0Cu), f34.y, fma(float(h3 & 0x30u), f34.z, fma(float(h3 & 0xC0u), f34.w, s)))); }
                sA[i] = fma(-31.5f, sx, s);
            }
            const uint u0B = p[4], u1B = p[5], u2B = p[6], u3B = p[7];
            const uint haB = hp[2], hbB = hp[3];
            const uint h0B = haB & 0xFFu, h1B = haB >> 8, h2B = hbB & 0xFFu, h3B = hbB >> 8;
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                float sx = 0.0f, s = 0.0f;
                { const float4 f0 = fp[4]; sx += (f0.x + f0.y) + (f0.z + f0.w); const float4 x0 = f0 * sc;
                  s = fma(float(u0B & 0x000Fu), x0.x, fma(float(u0B & 0x00F0u), x0.y, fma(float(u0B & 0x0F00u), x0.z, float(u0B & 0xF000u) * x0.w))); }
                { const float4 f1 = fp[5]; sx += (f1.x + f1.y) + (f1.z + f1.w); const float4 x1 = f1 * sc;
                  s = fma(float(u1B & 0x000Fu), x1.x, fma(float(u1B & 0x00F0u), x1.y, fma(float(u1B & 0x0F00u), x1.z, fma(float(u1B & 0xF000u), x1.w, s)))); }
                float sx2 = 0.0f;
                { const float4 f2 = fp[6]; sx2 += (f2.x + f2.y) + (f2.z + f2.w); const float4 x2 = f2 * sc;
                  s = fma(float(u2B & 0x000Fu), x2.x, fma(float(u2B & 0x00F0u), x2.y, fma(float(u2B & 0x0F00u), x2.z, fma(float(u2B & 0xF000u), x2.w, s)))); }
                { const float4 f3 = fp[7]; sx2 += (f3.x + f3.y) + (f3.z + f3.w); const float4 x3 = f3 * sc;
                  s = fma(float(u3B & 0x000Fu), x3.x, fma(float(u3B & 0x00F0u), x3.y, fma(float(u3B & 0x0F00u), x3.z, fma(float(u3B & 0xF000u), x3.w, s)))); }
                sx += sx2;
                { const float4 f04 = fp[4] * hsc; s = fma(float(h0B & 0x03u), f04.x, fma(float(h0B & 0x0Cu), f04.y, fma(float(h0B & 0x30u), f04.z, fma(float(h0B & 0xC0u), f04.w, s)))); }
                { const float4 f14 = fp[5] * hsc; s = fma(float(h1B & 0x03u), f14.x, fma(float(h1B & 0x0Cu), f14.y, fma(float(h1B & 0x30u), f14.z, fma(float(h1B & 0xC0u), f14.w, s)))); }
                { const float4 f24 = fp[6] * hsc; s = fma(float(h2B & 0x03u), f24.x, fma(float(h2B & 0x0Cu), f24.y, fma(float(h2B & 0x30u), f24.z, fma(float(h2B & 0xC0u), f24.w, s)))); }
                { const float4 f34 = fp[7] * hsc; s = fma(float(h3B & 0x03u), f34.x, fma(float(h3B & 0x0Cu), f34.y, fma(float(h3B & 0x30u), f34.z, fma(float(h3B & 0xC0u), f34.w, s)))); }
                acc[i] = fma(eff, sA[i] + fma(-31.5f, sx, s), acc[i]);
            }
        } else {
            device const ushort* p = (device const ushort*)(pl + 32 * li);
            const char2 c0 = as_type<char2>(p[0]), c1 = as_type<char2>(p[1]);
            const char2 c2 = as_type<char2>(p[2]), c3 = as_type<char2>(p[3]);
            const char2 c4 = as_type<char2>(p[4]), c5 = as_type<char2>(p[5]);
            const char2 c6 = as_type<char2>(p[6]), c7 = as_type<char2>(p[7]);
            const float4 w0 = float4(float(c0.x), float(c0.y), float(c1.x), float(c1.y));
            const float4 w1 = float4(float(c2.x), float(c2.y), float(c3.x), float(c3.y));
            const float4 w2 = float4(float(c4.x), float(c4.y), float(c5.x), float(c5.y));
            const float4 w3 = float4(float(c6.x), float(c6.y), float(c7.x), float(c7.y));
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                sA[i] = (dot(w0, fp[0]) + dot(w1, fp[1])) + (dot(w2, fp[2]) + dot(w3, fp[3]));
            }
            const char2 d0 = as_type<char2>(p[8]),  d1 = as_type<char2>(p[9]);
            const char2 d2 = as_type<char2>(p[10]), d3 = as_type<char2>(p[11]);
            const char2 d4 = as_type<char2>(p[12]), d5 = as_type<char2>(p[13]);
            const char2 d6 = as_type<char2>(p[14]), d7 = as_type<char2>(p[15]);
            const float4 v0 = float4(float(d0.x), float(d0.y), float(d1.x), float(d1.y));
            const float4 v1 = float4(float(d2.x), float(d2.y), float(d3.x), float(d3.y));
            const float4 v2 = float4(float(d4.x), float(d4.y), float(d5.x), float(d5.y));
            const float4 v3 = float4(float(d6.x), float(d6.y), float(d7.x), float(d7.y));
            for (int i = 0; i < n; ++i) {
                device const float4* fp = (device const float4*)(x + (ulong)xi[i] * K + xoff);
                const float sB = (dot(v0, fp[4]) + dot(v1, fp[5])) + (dot(v2, fp[6]) + dot(v3, fp[7]));
                acc[i] = fma(eff, sA[i] + sB, acc[i]);
            }
        }
    }
}

static inline void sk_dot_lpr8_bal5_g(int code, device const uchar* rp, int nsb, device const float* x, int K,
                                      thread const int* xi, int n, uint li, thread float* acc) {
    if (code == 4) sk_dot_lpr8_g_f32<4>(rp, nsb, x, K, xi, n, li, acc);
    else if (code == 5) sk_dot_lpr8_g_f32<5>(rp, nsb, x, K, xi, n, li, acc);
    else if (code == 3) sk_dot_lpr8_g_f32<3>(rp, nsb, x, K, xi, n, li, acc);
    else if (code == 6) sk_dot_lpr8_g_f32<6>(rp, nsb, x, K, xi, n, li, acc);
    else sk_dot_lpr8_g_f32<8>(rp, nsb, x, K, xi, n, li, acc);
}

// Compacted Indirect Grouped bal5 W_gu + SwiGLU (grid = (n_ff / 8, n_act), tg = 128, LPR=8, 0-ULP bit-exact, low-reg!)
kernel void q4m_moe_gu_v6_bal5_g(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                                 device const int* g [[buffer(2)]], device const float* xr [[buffer(3)]],
                                 device float* act [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                                 uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int e = g[SXG_ACT + int(gid.y)];
    const int off = g[SXG_OFF + e];
    const int n = g[SXG_OFF + e + 1] - off;
    const SxDesc d = desc[a.layer_base + e];
    const int n_embd = a.n_embd, nsb = n_embd >> 8;
    const uint sg = tid >> 5, lane = tid & 31, qtr = lane >> 3, li = lane & 7;
    const int r = int(gid.x) * 8 + int(sg) * 2 + int(qtr >> 1);
    if (r >= a.n_ff) return;
    const bool is_up = (qtr & 1u) != 0u;
    const ulong row_b = (ulong)nsb * sk_sb_rt(d.gu_code);
    device const uchar* rp = sec4 + d.off + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0) + (ulong)(is_up ? (a.n_ff + r) : r) * row_b;
    device const half* sxd = (device const half*)(sec4 + d.off);
    for (int j0 = 0; j0 < n; j0 += 4) {
        const int cnt = min(4, n - j0);
        int pr[4], xi[4];
        float acc[4];
        for (int i = 0; i < cnt; ++i) {
            pr[i] = g[SXG_ORD + off + j0 + i];
            xi[i] = pr[i] / a.topk;
        }
        sk_dot_lpr8_bal5_g(d.gu_code, rp, nsb, xr, n_embd, xi, cnt, li, acc);
        for (int i = 0; i < cnt; ++i) {
            const float ag = q4m_sum8(acc[i]);
            const float au = simd_shuffle_xor(ag, ushort(8));
            if (li == 0 && !is_up) {
                act[(ulong)pr[i] * a.n_ff + r] = (ag / (1.0f + exp(-ag))) * au / (a.sxd ? float(sxd[r]) : 1.0f);
            }
        }
    }
}

// Compacted Indirect Grouped bal5 W_dn -> ye[p][row] (grid = (n_embd / 16, n_act), tg = 128, LPR=8)
kernel void q4m_moe_dn_v6_bal5_g(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]],
                                 device const int* g [[buffer(2)]], device const float* act [[buffer(3)]],
                                 device float* ye [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                                 uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int e = g[SXG_ACT + int(gid.y)];
    const int off = g[SXG_OFF + e];
    const int n = g[SXG_OFF + e + 1] - off;
    const SxDesc d = desc[a.layer_base + e];
    const int n_ff = a.n_ff, nsb = n_ff >> 8;
    const uint sg = tid >> 5, lane = tid & 31, qtr = lane >> 3, li = lane & 7;
    const int row = int(gid.x) * 16 + int(sg) * 4 + int(qtr);
    if (row >= a.n_embd) return;
    const ulong row_b = (ulong)nsb * sk_sb_rt(d.dn_code);
    device const uchar* rp = sec4 + d.off + (ulong)d.dn_off + (ulong)row * row_b;
    for (int j0 = 0; j0 < n; j0 += 4) {
        const int cnt = min(4, n - j0);
        int pr[4];
        float acc[4];
        for (int i = 0; i < cnt; ++i) pr[i] = g[SXG_ORD + off + j0 + i];
        sk_dot_lpr8_bal5_g(d.dn_code, rp, nsb, act, n_ff, pr, cnt, li, acc);
        for (int i = 0; i < cnt; ++i) {
            const float v = q4m_sum8(acc[i]);
            if (li == 0) ye[(ulong)pr[i] * a.n_embd + row] = v;
        }
    }
}

// 8 pairs of one expert against one weight row: acc[i] += row . x_i, x_i = x + xi[i] * K
template <int CODE>
inline void sk_row_dot_g(device const uchar* rowp, int nsb, device const float* x, int K, thread const int* xi, uint lane, thread float* acc) {
    const int g = lane >> 3, in_g = (lane & 7) * 8, idx0 = g * 64 + in_g;
    constexpr int SBB = sk_sb_bytes(CODE);
    for (int sb = 0; sb < nsb; ++sb) {
        device const uchar* blk = rowp + sb * SBB;
        const float eff = sk_eff(blk, g);
        float q[8];
        sk_load8<CODE>(blk + 6, idx0, q);
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            device const float4* xp = (device const float4*)(x + (ulong)xi[t] * K + sb * 256 + idx0);
            const float4 xa = xp[0], xb = xp[1];
            float s = q[0] * xa.x;
            s += q[1] * xa.y; s += q[2] * xa.z; s += q[3] * xa.w;
            s += q[4] * xb.x; s += q[5] * xb.y; s += q[6] * xb.z; s += q[7] * xb.w;
            acc[t] += eff * s;
        }
    }
}
inline void sk_dot_g_code(int code, device const uchar* rowp, int nsb, device const float* x, int K, thread const int* xi, uint lane, thread float* acc) {
    switch (code) {
        case 1: sk_row_dot_g<1>(rowp, nsb, x, K, xi, lane, acc); break;
        case 2: sk_row_dot_g<2>(rowp, nsb, x, K, xi, lane, acc); break;
        case 3: sk_row_dot_g<3>(rowp, nsb, x, K, xi, lane, acc); break;
        case 4: sk_row_dot_g<4>(rowp, nsb, x, K, xi, lane, acc); break;
        case 5: sk_row_dot_g<5>(rowp, nsb, x, K, xi, lane, acc); break;
        case 6: sk_row_dot_g<6>(rowp, nsb, x, K, xi, lane, acc); break;
        case 7: sk_row_dot_g<7>(rowp, nsb, x, K, xi, lane, acc); break;
        default: sk_row_dot_g<8>(rowp, nsb, x, K, xi, lane, acc); break;
    }
}

// gu[p][r] for the pairs of expert gid.y; grid (2 n_ff / 4, 256), 128 threads.  Experts without pairs return at once.
kernel void q4m_moe_gu_t(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* g [[buffer(2)]],
                         device const float* xr [[buffer(3)]], device float* gu [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int e = int(gid.y);
    const int n = g[SXG_OFF + e + 1] - g[SXG_OFF + e];
    if (n == 0) return;
    const int rows = 2 * a.n_ff;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= rows) return;
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + e];
    const int nsb = a.n_embd >> 8;
    device const uchar* rowp = sec4 + d.off + (a.sxd ? (ulong)(2 * a.n_ff) : (ulong)0) + (ulong)row * nsb * sk_sb_rt(d.gu_code);
    for (int j0 = 0; j0 < n; j0 += 8) {
        int pr[8], xi[8];
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pr[i] = j0 + i < n ? g[SXG_ORD + g[SXG_OFF + e] + j0 + i] : -1;
            xi[i] = pr[i] >= 0 ? pr[i] / a.topk : 0;
            acc[i] = 0.0f;
        }
        sk_dot_g_code(d.gu_code, rowp, nsb, xr, a.n_embd, xi, lane, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0 && pr[i] >= 0) gu[(ulong)pr[i] * rows + row] = v;
        }
    }
}

// ye[p][r] for the pairs of expert gid.y; grid (n_embd / 4, 256), 128 threads
kernel void q4m_moe_dn_t(device const uchar* sec4 [[buffer(0)]], device const SxDesc* desc [[buffer(1)]], device const int* g [[buffer(2)]],
                         device const float* act [[buffer(3)]], device float* ye [[buffer(4)]], constant SxArgs& a [[buffer(5)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int e = int(gid.y);
    const int n = g[SXG_OFF + e + 1] - g[SXG_OFF + e];
    if (n == 0) return;
    const int row = int(gid.x) * 4 + int(tid >> 5);
    if (row >= a.n_embd) return;
    const uint lane = tid & 31;
    const SxDesc d = desc[a.layer_base + e];
    const int nsb = a.n_ff >> 8;
    device const uchar* rowp = sec4 + d.off + (ulong)d.dn_off + (ulong)row * nsb * sk_sb_rt(d.dn_code);
    for (int j0 = 0; j0 < n; j0 += 8) {
        int pr[8];
        float acc[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            pr[i] = j0 + i < n ? g[SXG_ORD + g[SXG_OFF + e] + j0 + i] : -1;
            acc[i] = 0.0f;
        }
        int xi[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xi[i] = pr[i] >= 0 ? pr[i] : 0;
        sk_dot_g_code(d.dn_code, rowp, nsb, act, a.n_ff, xi, lane, acc);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float v = simd_sum(acc[i]);
            if (lane == 0 && pr[i] >= 0) ye[(ulong)pr[i] * a.n_embd + row] = v;
        }
    }
}

// Offline calibration (STRATA_METAL_ACT_STATS): accumulate per-layer E[x_h^2] and per-expert E[a_h^2] + routing counts
struct ActStatArgs { int layer; int n_embd; int n_ff; int topk; int n_exp; int n_tok; };
kernel void q4m_acc_gu_sq(device const float* xrb [[buffer(0)]], device float* acc [[buffer(1)]],
                          device uint* cnt [[buffer(2)]], constant ActStatArgs& a [[buffer(3)]],
                          uint gid [[thread_position_in_grid]]) {
    if ((int)gid >= a.n_embd) return;
    float s = 0.0f;
    for (int t = 0; t < a.n_tok; ++t) {
        const float v = xrb[(ulong)t * a.n_embd + gid];
        s += v * v;
    }
    acc[(ulong)a.layer * a.n_embd + gid] += s;
    if (gid == 0) cnt[a.layer] += uint(a.n_tok);
}
kernel void q4m_acc_dn_sq(device const float* h [[buffer(0)]], device const int* ids [[buffer(1)]],
                          device float* acc [[buffer(2)]], device uint* cnt [[buffer(3)]],
                          constant ActStatArgs& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    const int e = int(gid.x), j = int(tid);
    if (e >= a.n_exp || j >= a.n_ff) return;
    const int np = a.n_tok * a.topk;
    float s = 0.0f;
    uint c = 0u;
    for (int p = 0; p < np; ++p) {
        if (ids[p] == e) {
            const float v = h[(ulong)p * a.n_ff + j];
            s += v * v;
            ++c;
        }
    }
    if (c > 0u) {
        const ulong idx = (ulong)(a.layer * a.n_exp + e);
        acc[idx * a.n_ff + j] += s;
        if (j == 0) cnt[idx] += c;
    }
}
// Prefill sxmm variant: b.HS is half[maxrows][n_ff] indexed by b.pos[p] (one TG per expert e = 0..255, 512 threads = n_ff)
kernel void q4m_acc_dn_sq_pf(device const half* hs [[buffer(0)]], device const int* ids [[buffer(1)]],
                             device const int* pos [[buffer(2)]], device float* acc [[buffer(3)]],
                             device uint* cnt [[buffer(4)]], constant ActStatArgs& a [[buffer(5)]],
                             uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int e = int(gid), j = int(tid);
    if (e >= a.n_exp || j >= a.n_ff) return;
    const int np = a.n_tok * a.topk;
    float s = 0.0f;
    uint c = 0u;
    for (int p = 0; p < np; ++p) {
        if (ids[p] == e) {
            const int row = pos[p];
            const float v = float(hs[(ulong)row * a.n_ff + j]);
            s += v * v;
            ++c;
        }
    }
    if (c > 0u) {
        const ulong idx = (ulong)(a.layer * a.n_exp + e);
        acc[idx * a.n_ff + j] += s;
        if (j == 0) cnt[idx] += c;
    }
}
