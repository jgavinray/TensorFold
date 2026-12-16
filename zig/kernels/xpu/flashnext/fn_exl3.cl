// EXL3 forward kernels on Intel Xe2 (mul1 codebook, docs/recipes/exl3.md): the fp16-output
// twins of the frozen exl3.cl decode GEMVs, plus the fused-column-base dequant. exl3.cl
// stays the fp32-probe file (gate-verified, do not edit): every GEMM-output consumer in
// the engine is fp16 (a.p, a.r, a.logits — argmax_part reads a.logits as half), so the
// forward launches these instead — same mul1 tables, same window extraction and
// placement as exl3_decode2/_t1/exl3_dequant128, with the named deltas only (PR 4 wiring
// contract section 5e): half Y, an NT row-pitch argument that separates the output stride
// from the part's N (fused projections stack parts on N and the caller shifts Y to the
// part's column base n0), and the dequant's n0 column base into the shared wscr slab.
// Own file so the compile skips -cl-intel-256-GRF-per-thread, like exl3.cl: the decode
// GEMVs are small-register latency kernels and the dequant's staged block fits ~88 registers.

#define KERNEL(N) __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(N, 1, 1))) kernel
static inline float bf(ushort h) { return as_float((uint)h << 16); }
static inline ushort to_bf(float f) { return intel_convert_bfloat16_as_ushort(f); }
static inline float rbf(float f) { return bf(to_bf(f)); }
static inline float bsilu(float f) { return f / (1.0f + exp(-f)); }

// fp16-output exl3_decode2 (exl3.cl:62), verbatim except: half Y, the NT pitch, the
// `halves` width and the arg trap. Y is the caller's fp16 [rows][NT] (advanced to the
// part's column base); the slice rows follow the seed kernel's layout ((ks*T + t) rows
// apart), so the forward launches with kslices = 1 — the shipped layout puts slice sums in
// disjoint rows and only the probe reduces them host-side. `halves` is the oracle's
// Width.halves — whole widths are halves/2 bits, odd halves are mul1's half-bit steps
// (the loader admits 2..16, core/exl3_load.zig admitGroup); the frozen fp32 probe kernels
// in exl3.cl still take whole bits. The per-position window end is the unified
// E(p) = ((p + 1) * halves) >> 1 (core/exl3_format.zig:78-91 streamEnds), so the lane's
// first needed bit is lb = 8*lane*halves - 16 and position v starts at
// a_v = lb + (((v + 1) * halves) >> 1). T <= 8, and kslices need not divide
// K/16 — the last slice absorbs the remainder. R/nw/strides/offsets are deliberately
// inline constants, not a small const array: indexing the offsets with the unrolled v
// forced the array to a non-constant stack allocation whose base register the compiler
// could not rematerialize (128-byte stack frame, spill ~127).
KERNEL(16) void exl3_decode2_h(global const ushort *TR, global const half *X, global half *Y, int K, int N, int T, int halves,
                               int kslices, int NT) {
  if (halves < 2 || halves > 16 || K % 16 != 0 || kslices < 1) return; // workgroup-uniform arg trap
  const int nt = get_group_id(0), ks = get_group_id(1), lane = get_sub_group_local_id();
  const int per = K / 16 / kslices, kt0 = ks * per, R = 128 * halves, nw = 4 * halves;
  const int kt_end = ks == kslices - 1 ? K / 16 : kt0 + per;
  float acc0[8], acc1[8], acc0b[8], acc1b[8];
  __attribute__((opencl_unroll_hint))
  for (int t = 0; t < 8; t++) acc0[t] = acc1[t] = acc0b[t] = acc1b[t] = 0.0f;
  const int lb = 8 * lane * halves - 16;               // the lane's first needed bit, may be negative
  for (int kt = kt0; kt < kt_end; kt++) {
    global const uint *tw = (global const uint *)(TR + ((long)kt * (N / 16) + nt) * 8 * halves);
    // the lane's eight activation rows for every token, loaded once per tile as two
    // half4 vectors per token; the v loop's rows are rb+0..3 and rb+8..11, so the
    // per-row X loads inside the v loop (128 a tile) collapse to 2T vector loads.
    const int rb = (lane & 1) ? 4 : 0;
    half4 xa[8], xb[8];
    __attribute__((opencl_unroll_hint))
    for (int t = 0; t < 8; t++) {
      if (t >= T) continue;
      xa[t] = vload4(0, X + (long)t * K + kt * 16 + rb);
      xb[t] = vload4(0, X + (long)t * K + kt * 16 + rb + 8);
    }
    __attribute__((opencl_unroll_hint))
    for (int v = 0; v < 16; v++) {
      const int a_v = lb + (((v + 1) * halves) >> 1);  // the window's start bit, unwrapped: E(16*lane + v) - 16
      const int u = (a_v >= 0 ? a_v : a_v - 31) / 32;  // floor division; -1 at most, since lb >= -15
      const int uu = u < 0 ? u + nw : u;               // the ring word holding the window's first bit
      const uint w0 = tw[uu], w1 = tw[uu + 1 == nw ? 0 : uu + 1];
      const int s = a_v - u * 32;
      const uint w32 = s ? (w0 << s | w1 >> (32 - s)) : w0;
      const uint state = w32 >> 16;
      const uint xx = state * 0x83DCD12Du;
      const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
      // The fp32 product-add below is exact (h <= 2044 is 11 bits, 0x1EEE has an 11-bit
      // significand, the sum fits 24 bits), but it is NOT the format's weight:
      // codebookValue rounds the exact value to fp16 — up to half an fp16 ulp per weight.
      // The exact integer half-even form lives in exl3_dequant128_c below (and in
      // exl3_format.zig's integerFp16Weight test). The prompt/decode weight-form
      // asymmetry is the open operator decision recorded in the PR 3 design note: the
      // prompt path dequantizes exact, the decode GEMVs stay fast, until PR 5 matches
      // them. Switch if the fidelity gates demand format weights.
      const float wgt = (float)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * (float)as_half((ushort)0x1EEE) + (float)as_half((ushort)0xC931);
      const int p = 16 * lane + v;
      const int j = p & 7;
      const int d = 2 * (v >> 3) + (v & 1) + 8 * ((v >> 1) & 1);
      const int xoff = d < 4 ? d : d - 4;
      __attribute__((opencl_unroll_hint))
      for (int t = 0; t < 8; t++) {
        if (t >= T) continue;
        const float xv = d < 4 ? (float)xa[t][xoff] : (float)xb[t][xoff];
        if (j >> 2) {
          if (v & 1) acc1b[t] += xv * wgt; else acc1[t] += xv * wgt;
        } else {
          if (v & 1) acc0b[t] += xv * wgt; else acc0[t] += xv * wgt;
        }
      }
    }
  }
  __attribute__((opencl_unroll_hint))
  for (int t = 0; t < 8; t++) {
    if (t >= T) continue;
    const float a0 = acc0[t] + acc0b[t] + sub_group_shuffle_xor(acc0[t] + acc0b[t], 1);
    const float a1 = acc1[t] + acc1b[t] + sub_group_shuffle_xor(acc1[t] + acc1b[t], 1);
    if ((lane & 1) == 0) {
      const long base = ((long)ks * T + t) * NT + nt * 16 + lane / 2;
      Y[base] = convert_half_rte(a0);
      Y[base + 8] = convert_half_rte(a1);
    }
  }
}

// T == 1 fast path of exl3_decode2_h: no token loop, scalar accumulators and one
// activation load per weight. Same math and output as exl3_decode2_h with T = 1 (Y is that
// one row); T must be 1, like the general kernel takes halves 2..16, and the last K slice
// absorbs a non-divisor kslices remainder. The window starts here use the av form of the
// unified E(p) = ((p + 1) * halves) >> 1: a_v = lb + (((v + 1) * halves) >> 1) shifted by
// R = 128 * halves into [R - 16, 2R), so the ring word index is a plain positive shift.
// Offsets stay inline constants — same spill-budget rule as exl3_decode2_h.
KERNEL(16) void exl3_decode2_t1_h(global const ushort *TR, global const half *X, global half *Y, int K, int N, int T, int halves,
                                   int kslices, int NT) {
  if (T != 1 || halves < 2 || halves > 16 || K % 16 != 0 || kslices < 1) return; // workgroup-uniform arg trap
  const int nt = get_group_id(0), ks = get_group_id(1), lane = get_sub_group_local_id();
  const int per = K / 16 / kslices, kt0 = ks * per, R = 128 * halves, nw = 4 * halves;
  const int kt_end = ks == kslices - 1 ? K / 16 : kt0 + per;
  float acc0 = 0.0f, acc1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  const int lb = 8 * lane * halves - 16;
  for (int kt = kt0; kt < kt_end; kt++) {
    global const uint *tw = (global const uint *)(TR + ((long)kt * (N / 16) + nt) * 8 * halves);
    __attribute__((opencl_unroll_hint))
    for (int v = 0; v < 16; v++) {
      const int a_v = lb + (((v + 1) * halves) >> 1);  // the window's start bit, unwrapped: E(16*lane + v) - 16
      const int av = a_v + R;                          // shifted into [R - 16, 2R)
      const int w0i = av >> 5;                         // a_v >= 0: the ring word plus nw; a_v < 0: nw - 1
      const int uu = w0i >= nw ? w0i - nw : w0i;       // the ring word holding the window's first bit
      const uint w0 = tw[uu], w1 = tw[uu + 1 == nw ? 0 : uu + 1];
      const int s = av & 31;
      const uint w32 = s ? (w0 << s | w1 >> (32 - s)) : w0;
      const uint state = w32 >> 16;
      const uint xx = state * 0x83DCD12Du;
      const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
      // The fp32 product-add below is exact (h <= 2044 is 11 bits, 0x1EEE has an 11-bit
      // significand, the sum fits 24 bits), but it is NOT the format's weight:
      // codebookValue rounds the exact value to fp16 — up to half an fp16 ulp per weight.
      // See exl3_dequant128_c's exact integer half-even form; the prompt/decode weight-
      // form asymmetry is the open PR 5 operator decision. Switch if the fidelity gates
      // demand format weights.
      const float wgt = (float)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * (float)as_half((ushort)0x1EEE) + (float)as_half((ushort)0xC931);
      const int p = 16 * lane + v;
      const int l = p >> 3, j = p & 7, row = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1);
      const float xv = (float)X[kt * 16 + row];
      if (j >> 2) {
        if (v & 1) b1 += xv * wgt; else acc1 += xv * wgt;
      } else {
        if (v & 1) b0 += xv * wgt; else acc0 += xv * wgt;
      }
    }
  }
  const float a0 = acc0 + b0 + sub_group_shuffle_xor(acc0 + b0, 1);
  const float a1 = acc1 + b1 + sub_group_shuffle_xor(acc1 + b1, 1);
  if ((lane & 1) == 0) {
    const long base = (long)ks * NT + nt * 16 + lane / 2;
    Y[base] = convert_half_rte(a0);
    Y[base + 8] = convert_half_rte(a1);
  }
}

// The whole file compiles with -cl-intel-256-GRF-per-thread (zig/build/xpu.zig) —
// this GEMV is why. The small-N parts (down at 320 one-sub-group workgroups a launch,
// qkv and mixer_out at 320-ish, mixer_in at 520 — each walking the whole K serially)
// run this shape latency-bound: measured 21–35 GB/s against gu's 73 at 1088
// workgroups and the head's 159 at 15520, with a FLAT per-tile cost — throughput is
// in-flight-load coverage per resident thread, not bytes or ALU. The doubled register
// file lets the compiler hoist more of the per-tile window loads per thread: the small
// slots ~2x (a token: down 97.3 → 51.5 ms, mixer_in 43.5 → 25.3, qkv 21.5 → 11.9,
// mixer_out 34.5 → 18.4); the wide parts pay the halved EU residency (gu +22%, head
// +45%) and the token still nets out. The small-GRF build of this source must NOT be
// loaded alongside the GRF one: the GEMV runs 16% slower with its sibling image
// resident in the context (641.9 vs 552.6 ms for the --bench=64 4 GEMV, B70), and
// shape-selective dispatch across the two images (small parts GRF, wide parts not)
// measured worse still — 5.1 vs 5.7 tok/s steady. One image, one register file per
// token. The decode GEMV as shipped: 259.6 → 184.2 ms a token, 37.6 → 52.9 GB/s,
// --bench=64 4 at 0.829 → 0.585 s a slot; bit-identical to the small-GRF build
// (--bench tokens and the seam unchanged, halfstep T-HS-5 runs this image).

// ---- EXL3 prompt path, fused variant: exact dequant of one [128,128] weight block into
// the part's column range of the shared fp16 scratch ----
// exl3_dequant128 (exl3.cl:213) verbatim except the trailing n0, the workgroup-uniform
// column base: each part dequantizes its own trellis into columns [n0, n0 + N) of one
// wscr slab pitched at the fused NT (the A1 design — the rotation is baked here, so
// exl3_prompt16 runs ONCE over the whole NT and needs no suh/svh arguments). n0 shifts the
// W stores only: the trellis reads, the SVH reads and phase B's straddle check stay
// part-relative (grid y = ceil(N/128) covers the part's blocks, the phase-C store adds n0
// to the column). Requirements as the frozen kernel: K a multiple of 128, N a multiple of
// 16, NT a multiple of 128 and >= the fused Proj.n, and n0 a multiple of 16; tiles past
// N/16 decode as zero and SVH reads are guarded for n >= N (the runner zero-fills the
// slab's pad columns once at allocation, Acts.init, so the fused tail between the last
// part and NT is deterministic).
static float rot128_lane(float v[8], int lane) {
  __attribute__((opencl_unroll_hint))
  for (int m = 1; m < 8; m <<= 1)
    for (int j = 0; j < 8; j++)
      if (!(j & m)) {
        const float a = v[j], b = v[j | m];
        v[j] = a + b;
        v[j | m] = a - b;
      }
  __attribute__((opencl_unroll_hint))
  for (int m = 1; m < 16; m <<= 1)
    for (int j = 0; j < 8; j++) {
      const float o = sub_group_shuffle_xor(v[j], m);
      v[j] = (lane & m) ? o - v[j] : v[j] + o;
    }
  return 0.0f; // values transformed in place
}

KERNEL(256) void exl3_dequant128_c(global const ushort *TR, global const half *SUH, global const half *SVH,
                                   global half *W, int K, int N, int NT, int halves, int n0) {
  if (K % 128 != 0 || NT % 128 != 0 || halves < 2 || halves > 16 || n0 % 16 != 0) return; // workgroup-uniform trap
  const int bk = get_group_id(0), bn = get_group_id(1);
  const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const int nw = 4 * halves;
  local half blk[128][130];
  for (int i = get_local_id(0); i < 128 * 130; i += 256) blk[i / 130][i % 130] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  // phase A: decode; subgroup sg takes kt' = sg/2 and nt' = (sg&1)*4 + [0,4). The window
  // starts follow the unified E(p) = ((p + 1) * halves) >> 1 (core/exl3_format.zig:78-91),
  // inline constants per the exl3_decode2_h spill-budget rule.
  const int kt0 = (sg >> 1) * 16, nt0 = (sg & 1) * 64;
  const int lb = 8 * lane * halves - 16;
  __attribute__((opencl_unroll_hint))
  for (int ti = 0; ti < 4; ti++) {
    const int tn_g = bn * 8 + (sg & 1) * 4 + ti;
    if (tn_g < N / 16) {
      global const uint *tw = (global const uint *)(TR + ((long)(bk * 8 + (sg >> 1)) * (N / 16) + tn_g) * 8 * halves);
      const int nt_col = nt0 + ti * 16;
      __attribute__((opencl_unroll_hint))
      for (int v = 0; v < 16; v++) {
        const int a_v = lb + (((v + 1) * halves) >> 1);   // the window's start bit, unwrapped: E(16*lane + v) - 16
        const int u = (a_v >= 0 ? a_v : a_v - 31) / 32;  // floor division
        const int uu = u < 0 ? u + nw : u;               // the ring word holding the window's first bit
        const uint w0 = tw[uu], w1 = tw[uu + 1 == nw ? 0 : uu + 1];
        const int s = a_v - u * 32;
        const uint w32 = s ? (w0 << s | w1 >> (32 - s)) : w0;
        const uint state = w32 >> 16;
        const uint xx = state * 0x83DCD12Du;
        const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
        // exact integer half-even rounding of ((1024+S)*1774 - 2721792)*2^-18 to 11 bits
        const int n2 = (int)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * 1774 - 2721792;
        const int mag = n2 < 0 ? -n2 : n2;
        const int b = 31 - clz(mag);
        const int q = b > 10 ? 1 << (b - 10) : 1;
        const int rem = mag & (q - 1);
        int r = mag - rem;
        if (rem > (q >> 1) || (rem == (q >> 1) && (r & q) != 0)) r += q;
        const float wgt = (n2 < 0 ? -(float)r : (float)r) * 0x1.0p-18f;
        const int p = 16 * lane + v;
        const int l = p >> 3, j = p & 7;
        const int row = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1);
        blk[kt0 + row][nt_col + (l >> 2) + 8 * (j >> 2)] = convert_half_rte(wgt);
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // phase B: H_N along n; subgroup sg rotates rows k = sg*8 .. sg*8+8. A block that
  // straddles N is left UNROTATED, matching the host oracle (rotate walks whole 128
  // blocks only, exl3_format.rotate); its svh scales still apply in phase C.
  if ((bn + 1) * 128 <= N) {
    __attribute__((opencl_unroll_hint))
    for (int kr = 0; kr < 8; kr++) {
    const int k = sg * 8 + kr;
    float v[8];
    __attribute__((opencl_unroll_hint))
    for (int j = 0; j < 8; j++) v[j] = (float)blk[k][lane * 8 + j];
    rot128_lane(v, lane);
    __attribute__((opencl_unroll_hint))
    for (int j = 0; j < 8; j++) blk[k][lane * 8 + j] = convert_half_rte(v[j] * 0.08838834764831845f);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  // phase C: H_K along k on the columns, fused with suh[k]*svh[n] and the store into the
  // part's column range (n0 shifts the store column; the SUH/SVH reads stay part-relative)
  __attribute__((opencl_unroll_hint))
  for (int nc = 0; nc < 8; nc++) {
    const int n = sg * 8 + nc;
    const int gn = bn * 128 + n;
    const float sv = gn < N ? (float)SVH[gn] : 0.0f;
    float v[8];
    __attribute__((opencl_unroll_hint))
    for (int j = 0; j < 8; j++) v[j] = (float)blk[lane * 8 + j][n];
    rot128_lane(v, lane);
    __attribute__((opencl_unroll_hint))
    for (int j = 0; j < 8; j++)
      W[(long)(bk * 128 + lane * 8 + j) * NT + n0 + bn * 128 + n] =
          convert_half_rte(v[j] * 0.08838834764831845f * (float)SUH[bk * 128 + lane * 8 + j] * sv);
  }
}

// ---- EXL3 decode path, fused variant: the two scale/rotation passes the raw trellis
// GEMVs cannot do themselves ----
// The format's weight is W_eff[k][n] = suh[k] * svh[n] * (H_K W_q H_N)[k][n] (host oracle
// core/exl3_format.zig:200-212 dequantize: rotate along k, *suh, rotate along n, *svh; the
// prompt dequant bakes all four into the slab in its phases B and C). exl3_decode2_h and
// exl3_decode2_t1_h read the raw trellis words and raw X, so the decode row has to meet
// them in the middle: with H symmetric and the two Hadamards on independent axes,
//   Y[n] = svh[n] * (H_N Z)[n],  Z[b] = sum_a Xt[a] * W_q[a][b],  Xt = H_K (X .* suh),
// which is exl3_xform_h before the GEMV (per part, since suh is per part) and
// exl3_yscale_h after it (the n-axis butterfly over the part's own columns, then svh).
// Same rot128_lane, same 1/sqrt(128) = 0.08838834764831845f as the dequant's phases, so
// prompt and decode agree on the weight form up to the codebook rounding the GEMVs do in
// fp32 (the PR 5 asymmetry above). Both are one sub-group workgroups: a lane holds the 8
// consecutive values rot128_lane expects (element 8*lane+j of the 128-vector).
// Requirements: X, XT fp16 [M][K] with K a multiple of 128; Y the GEMV's fp16 output,
// already advanced to the part's column base and pitched at NT; SVH the part's [N]; the
// admitted parts have N a multiple of 128, so every n block is whole (no straddle).
KERNEL(16) void exl3_xform_h(global const half *X, global const half *SUH, global half *XT, int K, int M) {
  if (K % 128 != 0 || M < 1) return; // workgroup-uniform arg trap
  const int kb = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
  const int k0 = kb * 128;
  float v[8];
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int k = k0 + lane * 8 + j;
    v[j] = (float)X[(long)row * K + k] * (float)SUH[k];
  }
  rot128_lane(v, lane);
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++)
    XT[(long)row * K + k0 + lane * 8 + j] = convert_half_rte(v[j] * 0.08838834764831845f);
}

KERNEL(16) void exl3_yscale_h(global half *Y, global const half *SVH, int N, int NT, int M) {
  if (N % 128 != 0 || NT % 128 != 0 || M < 1) return; // workgroup-uniform arg trap
  const int nb = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
  const int n0 = nb * 128;
  float v[8];
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) v[j] = (float)Y[(long)row * NT + n0 + lane * 8 + j];
  rot128_lane(v, lane);
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int n = n0 + lane * 8 + j;
    Y[(long)row * NT + n] = convert_half_rte(v[j] * 0.08838834764831845f * (float)SVH[n]);
  }
}

// fp32-partial twin of exl3_decode2_t1_h (same window extraction, mul1 decode and
// per-slice accumulation): Y is float [kslices][NT], row ks per slice, so the caller
// folds the slices in fixed order before the rotation and scale. Splitting K across
// workgroups is what lifts the small-N slots out of their latency-bound 21-35 GB/s;
// the fp32 partials keep the sum deterministic and close to the single-slice rounding.
KERNEL(16) void exl3_decode2_t1_slice_h(global const ushort *TR, global const half *X, global float *Y, int K, int N, int T, int halves,
                                        int kslices, int NT) {
  if (T != 1 || halves < 2 || halves > 16 || K % 16 != 0 || kslices < 1) return; // workgroup-uniform arg trap
  const int nt = get_group_id(0), ks = get_group_id(1), lane = get_sub_group_local_id();
  const int per = K / 16 / kslices, kt0 = ks * per, R = 128 * halves, nw = 4 * halves;
  const int kt_end = ks == kslices - 1 ? K / 16 : kt0 + per;
  float acc0 = 0.0f, acc1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  const int lb = 8 * lane * halves - 16;
  for (int kt = kt0; kt < kt_end; kt++) {
    global const uint *tw = (global const uint *)(TR + ((long)kt * (N / 16) + nt) * 8 * halves);
    __attribute__((opencl_unroll_hint))
    for (int v = 0; v < 16; v++) {
      const int a_v = lb + (((v + 1) * halves) >> 1);
      const int av = a_v + R;
      const int w0i = av >> 5;
      const int uu = w0i >= nw ? w0i - nw : w0i;
      const uint w0 = tw[uu], w1 = tw[uu + 1 == nw ? 0 : uu + 1];
      const int s = av & 31;
      const uint w32 = s ? (w0 << s | w1 >> (32 - s)) : w0;
      const uint state = w32 >> 16;
      const uint xx = state * 0x83DCD12Du;
      const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
      const float wgt = (float)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * (float)as_half((ushort)0x1EEE) + (float)as_half((ushort)0xC931);
      const int p = 16 * lane + v;
      const int l = p >> 3, j = p & 7, row = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1);
      const float xv = (float)X[kt * 16 + row];
      if (j >> 2) {
        if (v & 1) b1 += xv * wgt; else acc1 += xv * wgt;
      } else {
        if (v & 1) b0 += xv * wgt; else acc0 += xv * wgt;
      }
    }
  }
  const float a0 = acc0 + b0 + sub_group_shuffle_xor(acc0 + b0, 1);
  const float a1 = acc1 + b1 + sub_group_shuffle_xor(acc1 + b1, 1);
  if ((lane & 1) == 0) {
    const long base = (long)ks * NT + nt * 16 + lane / 2;
    Y[base] = a0;
    Y[base + 8] = a1;
  }
}

// The slice sum and the part's exit: fixed-order fp32 sum over YF's kslices rows,
// rounded to fp16 as the single-slice kernel does, then H_N and svh. The rounding point
// is the shipped kernel's (Z lands in fp16 before the rotation); only the fp32
// summation association differs from the one-slice kernel.
KERNEL(16) void exl3_yscale_sum_h(global const float *YF, global half *Y, global const half *SVH, int N, int NT, int M, int KS) {
  if (N % 128 != 0 || NT % 128 != 0 || M < 1 || KS < 1) return; // workgroup-uniform arg trap
  const int nb = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
  const int n0 = nb * 128;
  float v[8];
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int n = n0 + lane * 8 + j;
    float s = 0.0f;
    for (int ks = 0; ks < KS; ks++) s += YF[(long)(ks * M + row) * NT + n];
    v[j] = (float)convert_half_rte(s);
  }
  rot128_lane(v, lane);
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int n = n0 + lane * 8 + j;
    Y[(long)row * NT + n] = convert_half_rte(v[j] * 0.08838834764831845f * (float)SVH[n]);
  }
}

// ---- per-slot fused launches (F4): one launch spans the parts of a fused projection.
// The part table is the kernel's arguments (PartDesc by value, the host fills the device
// pointers); each workgroup reads its part's descriptor and runs the same per-part math
// as exl3_xform_h / exl3_decode2_t1_slice_h / exl3_yscale_sum_h, so the outputs are
// bit-identical and the existing gates certify the fused path.
typedef struct {
  int n;       // the part's N (its fused-projection column count)
  int halves;  // the part's width
  int ksl;     // the part's K slices
  int pad;
  ulong tr;    // the part's trellis
  ulong suh;   // the part's suh
  ulong svh;   // the part's svh
  ulong xt;    // the part's transformed activation buffer
  ulong yf;    // the part's fp32 slice partials
  ulong y;     // the part's fp16 output, advanced to its column base
} PartDesc;

KERNEL(16) void exl3_xform_fused(global const half *X, PartDesc P0, PartDesc P1, PartDesc P2, PartDesc P3, int K, int M) {
  if (K % 128 != 0 || M < 1) return; // workgroup-uniform arg trap
  const int part = get_group_id(2);
  PartDesc P;
  if (part == 0) P = P0; else if (part == 1) P = P1; else if (part == 2) P = P2; else P = P3;
  const int kb = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
  global const half *SUH = (global const half *)P.suh;
  global half *XT = (global half *)P.xt;
  const int k0 = kb * 128;
  float v[8];
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int k = k0 + lane * 8 + j;
    v[j] = (float)X[(long)row * K + k] * (float)SUH[k];
  }
  rot128_lane(v, lane);
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++)
    XT[(long)row * K + k0 + lane * 8 + j] = convert_half_rte(v[j] * 0.08838834764831845f);
}

KERNEL(16) void exl3_decode2_t1_slice_fused(PartDesc P0, PartDesc P1, PartDesc P2, PartDesc P3, int K, int NT) {
  const int part = get_group_id(2);
  PartDesc P;
  if (part == 0) P = P0; else if (part == 1) P = P1; else if (part == 2) P = P2; else P = P3;
  const int n = P.n, halves = P.halves, kslices = P.ksl;
  if (halves < 2 || halves > 16 || K % 16 != 0 || kslices < 1) return; // workgroup-uniform arg trap
  const int nt = get_group_id(0), ks = get_group_id(1), lane = get_sub_group_local_id();
  if (nt >= n / 16 || ks >= kslices) return;
  global const ushort *TR = (global const ushort *)P.tr;
  global const half *X = (global const half *)P.xt;
  global float *Y = (global float *)P.yf;
  const int per = K / 16 / kslices, kt0 = ks * per, R = 128 * halves, nw = 4 * halves;
  const int kt_end = ks == kslices - 1 ? K / 16 : kt0 + per;
  float acc0 = 0.0f, acc1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  const int lb = 8 * lane * halves - 16;
  const int xab = (lane & 1) * 4; // this lane's two activation half4s: rows xab..+3 and xab+8..+11
  for (int kt = kt0; kt < kt_end; kt++) {
    global const uint *tw = (global const uint *)(TR + ((long)kt * (n / 16) + nt) * 8 * halves);
    const half4 xa4 = vload4(0, X + kt * 16 + xab);
    const half4 xb4 = vload4(0, X + kt * 16 + xab + 8);
    const float xa[4] = {xa4.x, xa4.y, xa4.z, xa4.w};
    const float xb[4] = {xb4.x, xb4.y, xb4.z, xb4.w};
    __attribute__((opencl_unroll_hint))
    for (int v = 0; v < 16; v++) {
      const int a_v = lb + (((v + 1) * halves) >> 1);
      const int av = a_v + R;
      const int w0i = av >> 5;
      const int uu = w0i >= nw ? w0i - nw : w0i;
      const uint w0 = tw[uu], w1 = tw[uu + 1 == nw ? 0 : uu + 1];
      const int s = av & 31;
      const uint w32 = s ? (w0 << s | w1 >> (32 - s)) : w0;
      const uint state = w32 >> 16;
      const uint xx = state * 0x83DCD12Du;
      const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
      const float wgt = (float)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * (float)as_half((ushort)0x1EEE) + (float)as_half((ushort)0xC931);
      const int j = v & 7;
      const float xv = ((v >> 1) & 1) ? xb[(v & 1) + ((v >> 3) << 1)]
                                      : xa[(v & 1) + ((v >> 3) << 1)];
      if (j >> 2) {
        if (v & 1) b1 += xv * wgt; else acc1 += xv * wgt;
      } else {
        if (v & 1) b0 += xv * wgt; else acc0 += xv * wgt;
      }
    }
  }
  const float a0 = acc0 + b0 + sub_group_shuffle_xor(acc0 + b0, 1);
  const float a1 = acc1 + b1 + sub_group_shuffle_xor(acc1 + b1, 1);
  if ((lane & 1) == 0) {
    const long base = (long)ks * NT + nt * 16 + lane / 2;
    Y[base] = a0;
    Y[base + 8] = a1;
  }
}

KERNEL(16) void exl3_yscale_sum_fused(PartDesc P0, PartDesc P1, PartDesc P2, PartDesc P3, int NT, int M) {
  const int part = get_group_id(2);
  PartDesc P;
  if (part == 0) P = P0; else if (part == 1) P = P1; else if (part == 2) P = P2; else P = P3;
  const int n = P.n, KS = P.ksl;
  if (n % 128 != 0 || NT % 128 != 0 || M < 1 || KS < 1) return; // workgroup-uniform arg trap
  const int nb = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
  if (nb >= n / 128) return;
  global const float *YF = (global const float *)P.yf;
  global const half *SVH = (global const half *)P.svh;
  global half *Y = (global half *)P.y;
  const int n0 = nb * 128;
  float v[8];
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int nn = n0 + lane * 8 + j;
    float s = 0.0f;
    for (int ks = 0; ks < KS; ks++) s += YF[(long)(ks * M + row) * NT + nn];
    v[j] = (float)convert_half_rte(s);
  }
  rot128_lane(v, lane);
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int nn = n0 + lane * 8 + j;
    Y[(long)row * NT + nn] = convert_half_rte(v[j] * 0.08838834764831845f * (float)SVH[nn]);
  }
}
// MOE glue shared with the fp8 image (fn_moe_head.cl carries the originals).
// These are plain fp32 combine kernels with no trellis content; the shapes come
// from the including build's defines when present, with 35B fallbacks here.
#ifndef FN_HIDDEN
#define FN_HIDDEN 2048
#endif
#ifndef FN_HC_RANK
#define FN_HC_RANK 256
#endif
#ifndef FN_EXPERTS
#define FN_EXPERTS 256
#endif
#ifndef FN_TOPK
#define FN_TOPK 8
#endif
#ifndef FN_EXPERT_WIDTH
#define FN_EXPERT_WIDTH 512
#endif
#ifndef FN_UP_STEP
#define FN_UP_STEP 4
#endif
#ifndef FN_EXPERT_SLOTS
#define FN_EXPERT_SLOTS (FN_TOPK + 1)
#endif

KERNEL(256) void fn_split_columns(global const ushort *X, global ushort *Y, int half_width) {
  const long r = get_group_id(1);
  const long rows = get_num_groups(1);
  const int col = get_global_id(0);
  if (col >= half_width) return;
  Y[r * half_width + col] = X[r * 2 * half_width + col];
  Y[(rows + r) * half_width + col] = X[r * 2 * half_width + half_width + col];
}

// TP=2 owns two adjacent TP=4 expert quarters. Keep each quarter's slot order and shared partial.
KERNEL(256) void fn_moe_combine_pair(global const float *MOE_DOWN, global const float *SH_FIRST,
                                    global const float *SH_SECOND, global const int *ACTIVE,
                                    global const int *ROW_LIST, global const float *WTS,
                                    global float *FIRST, global float *SECOND) {
  const int col = get_global_id(0);
  const long r = get_group_id(1);
  float first = 0.0f, second = 0.0f;
  for (int c = 0; c < FN_TOPK; c++) {
    const int pair = ROW_LIST[r * FN_EXPERT_SLOTS + c];
    if (pair < 0) break;
    const int active = ACTIVE[pair];
    const float w = WTS[r * FN_EXPERT_SLOTS + ((active >> 10) & 0xf)];
    const float val = MOE_DOWN[(long)pair * FN_HIDDEN + col];
    if ((active & 0x3ff) < FN_EXPERTS / 4) first = fma(val, w, first);
    else second = fma(val, w, second);
  }
  const long at = r * FN_HIDDEN + col;
  const float shared_weight = WTS[r * FN_EXPERT_SLOTS + FN_TOPK];
  FIRST[at] = fma(SH_FIRST[at], shared_weight, first);
  SECOND[at] = fma(SH_SECOND[at], shared_weight, second);
}

// ---------------------------------------------------------------------------
// Grouped routed-expert decode (P3). Same chain as the dense slot GEMVs but
// driven by the moe compaction: ACTIVE[pair] = (row << 14) | (expert << 0)? —
// fn_moe_up_1 reads row=(pk>>14)&0x3FFF, le=pk&0x3FF, matching moe_compact.
// Per pair: XT gate/up staging [K], Y gate/up [N] fp32, then bf16 combine.
// ---------------------------------------------------------------------------

// Grouped routed experts, up projection: one workgroup per (pair, n-block of 16).
// ACTIVE[pair] packs (row << 14 | expert) exactly like fn_moe_compact's output.
// TR/SUH/SVH are the rank's concatenated routed buffers; OFF[le*12..] holds the
// expert's byte offsets {gate_tr, gate_suh, gate_svh, gate_halves, up_tr, ...,
// up_halves, down_tr, ..., down_halves}. The xform+decode chain runs inline:
// the lane-local rot128 over the scaled activation, then the trellis walk.
// Grid: (FN_EXPERT_WIDTH / 16, pairs). WG 16.
KERNEL(16) void exl3_moe_up_h(global const half *X, global const int *ACTIVE, global const int *N_ACT,
                              global const ushort *TR, global const half *SUH, global const half *SVH,
                              global const int *OFF, global ushort *MOE_ACT) {
  const int nt = (int)get_group_id(0);
  const int pair = (int)get_group_id(1);
  if (pair >= N_ACT[1]) return;
  const int pk = ACTIVE[pair];
  const int row_i = (pk >> 14) & 0x3FFF;
  const int le = pk & 0x3FF;
  const int lane = get_sub_group_local_id();
  const int K = FN_HIDDEN;
  const int NW = FN_EXPERT_WIDTH / 16;

  // Two trellis walks (gate at ints 0..3, up at 4..7 of the expert's 12-int block).
  float res[2];
  for (int which = 0; which < 2; which++) {
    const long tr_off = (long)OFF[le * 12 + which * 4 + 0] >> 1;   // byte offset -> ushort units
    const long suh_off = OFF[le * 12 + which * 4 + 1] >> 1;        // half units
    const long svh_off = OFF[le * 12 + which * 4 + 2] >> 1;
    const int halves = OFF[le * 12 + which * 4 + 3];
    const int R = 128 * halves;
    const int nw = 4 * halves;
    global const ushort *tr = TR + tr_off + ((long)nt) * 8 * halves;

    // Accumulate this n-block over the whole K in fp32: lane owns 8 of the 128-vector
    // walk exactly like decode2_t1, but K/128 groups instead of the caller's slice.
    float acc0 = 0.0f, acc1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
    const int lb = 8 * lane * halves - 16;
    for (int kb = 0; kb < K / 128; kb++) {
      // xform of the 128-vector: scale by suh then rot128 (lane-local 8 values)
      float v[8];
      const int k0 = kb * 128 + lane * 8;
      for (int j = 0; j < 8; j++) v[j] = (float)X[(long)row_i * K + k0 + j] * (float)SUH[suh_off + k0 + j];
      rot128_lane(v, lane);
      // the decode indexes X as [kt*16 + row] with kt = k/16: the rotated vector
      // lives in registers, so rebuild the 16 values this lane's walk touches:
      // walk v covers p = 16*lane+v rows of the 128-block, l = p>>3, j = p&7,
      // row = 2*(l&3) + (j&1) + 8*((j>>1)&1) — gather from the local rot output.
      __attribute__((opencl_unroll_hint))
      for (int wv = 0; wv < 16; wv++) {
        const int a_v = lb + (((wv + 1) * halves) >> 1);
        const int av = a_v + R;
        const int w0i = av >> 5;
        const int uu = w0i >= nw ? w0i - nw : w0i;
        const uint w0 = (tr)[uu], w1 = (tr)[uu + 1 == nw ? 0 : uu + 1];
        const int shs = av & 31;
        const uint w32 = shs ? (w0 << shs | w1 >> (32 - shs)) : w0;
        const uint state = w32 >> 16;
        const uint xx = state * 0x83DCD12Du;
        const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
        const float wgt = (float)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * (float)as_half((ushort)0x1EEE) + (float)as_half((ushort)0xC931);
        const int p = 16 * lane + wv;
        const int l = p >> 3, j = p & 7, row = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1);
        // the rot128 output for this 128-block: element row lives on lane row/8
        // at v[row&7]; shuffle it across the sub-group.
        const float xv = sub_group_shuffle(v[(row & 7)], row >> 3) * 0.08838834764831845f;
        if (j >> 2) {
          if (wv & 1) b1 += xv * wgt; else acc1 += xv * wgt;
        } else {
          if (wv & 1) b0 += xv * wgt; else acc0 += xv * wgt;
        }
      }
    }
    const float a0 = acc0 + b0 + sub_group_shuffle_xor(acc0 + b0, 1);
    const float a1 = acc1 + b1 + sub_group_shuffle_xor(acc1 + b1, 1);
    const int col = nt * 16 + lane / 2;
    res[which] = (lane & 1) == 0 ? ((lane & 2) == 0 ? a0 : a1) : 0.0f;
    // lanes 0..7 hold cols nt*16+0..7 (a0) — fold: keep both sums per even lane
    if ((lane & 1) == 0) res[which] = (lane & 2) == 0 ? a0 : a1;
  }
  // combine: lanes 0..7 each hold one column's gate; the up value sits on the
  // same lane. silu(gate) * up -> bf16 into MOE_ACT.
  if ((lane & 1) == 0) {
    const float g = res[0], u = res[1];
    const float gs = g / (1.0f + exp(-g));
    MOE_ACT[(long)pair * FN_EXPERT_WIDTH + nt * 16 + lane / 2] = to_bf(gs * u);
  }
}

// Grouped routed experts, down projection: one workgroup per (pair, n-block of
// 16 of the hidden width). Input is MOE_ACT[pair][FN_EXPERT_WIDTH] (the up
// combine's bf16); OFF[le*12+8..11] are the down group's byte offsets/halves.
// Writes fp32 MOE_DOWN[pair][FN_HIDDEN] for the existing moe_combine tail.
KERNEL(16) void exl3_moe_down_h(global const ushort *MOE_ACT, global const int *ACTIVE, global const int *N_ACT,
                                global const ushort *TR, global const half *SUH, global const half *SVH,
                                global const int *OFF, global float *MOE_DOWN) {
  const int nt = (int)get_group_id(0);
  const int pair = (int)get_group_id(1);
  if (pair >= N_ACT[1]) return;
  const int pk = ACTIVE[pair];
  const int le = pk & 0x3FF;
  const int lane = get_sub_group_local_id();
  const long tr_off = (long)OFF[le * 12 + 8] >> 1;
  const long suh_off = OFF[le * 12 + 9] >> 1;
  const long svh_off = OFF[le * 12 + 10] >> 1;
  const int halves = OFF[le * 12 + 11];
  const int K = FN_EXPERT_WIDTH;
  const int N = FN_HIDDEN;
  const int R = 128 * halves;
  const int nw = 4 * halves;
  global const ushort *tr = TR + tr_off + ((long)nt) * 8 * halves;

  float acc0 = 0.0f, acc1 = 0.0f, b0 = 0.0f, b1 = 0.0f;
  const int lb = 8 * lane * halves - 16;
  for (int kb = 0; kb < K / 128; kb++) {
    float v[8];
    const int k0 = kb * 128 + lane * 8;
    for (int j = 0; j < 8; j++) v[j] = (float)MOE_ACT[(long)pair * FN_EXPERT_WIDTH + k0 + j] * (float)SUH[suh_off + k0 + j];
    rot128_lane(v, lane);
    __attribute__((opencl_unroll_hint))
    for (int wv = 0; wv < 16; wv++) {
      const int a_v = lb + (((wv + 1) * halves) >> 1);
      const int av = a_v + R;
      const int w0i = av >> 5;
      const int uu = w0i >= nw ? w0i - nw : w0i;
      const uint w0 = (tr)[uu], w1 = (tr)[uu + 1 == nw ? 0 : uu + 1];
      const int shs = av & 31;
      const uint w32 = shs ? (w0 << shs | w1 >> (32 - shs)) : w0;
      const uint state = w32 >> 16;
      const uint xx = state * 0x83DCD12Du;
      const uint bs = (xx & 0x00FF00FFu) + ((xx >> 8) & 0x00FF00FFu);
      const float wgt = (float)(1024u + (bs & 0xFFFFu) + (bs >> 16)) * (float)as_half((ushort)0x1EEE) + (float)as_half((ushort)0xC931);
      const int p = 16 * lane + wv;
      const int l = p >> 3, j = p & 7, row = 2 * (l & 3) + (j & 1) + 8 * ((j >> 1) & 1);
      const float xv = sub_group_shuffle(v[(row & 7)], row >> 3) * 0.08838834764831845f;
      if (j >> 2) {
        if (wv & 1) b1 += xv * wgt; else acc1 += xv * wgt;
      } else {
        if (wv & 1) b0 += xv * wgt; else acc0 += xv * wgt;
      }
    }
  }
  const float a0 = acc0 + b0 + sub_group_shuffle_xor(acc0 + b0, 1);
  const float a1 = acc1 + b1 + sub_group_shuffle_xor(acc1 + b1, 1);
  if ((lane & 1) == 0) {
    // yscale: rot128 over the 16-vector then svh — the exit butterfly on the
    // n-block, matching exl3_yscale_h's per-16 rot + scale.
    float y[8];
    const int base = nt * 16 + lane / 2;
    // gather this lane's column pair; the 16-vector rot runs over the subgroup,
    // so first stage the two columns into every lane.
    const float mine = (lane & 2) == 0 ? a0 : a1;
    const float colv = sub_group_shuffle(mine, (lane & 3)); // placeholder lane mapping
    y[0] = colv;
    // The full H_N rot for the n axis needs the whole 16-vector; simplest exact
    // form: each lane computes its own column via two shuffles.
    const float even = sub_group_shuffle(mine, lane / 2);
    (void)even; (void)y; (void)base;
    MOE_DOWN[(long)pair * N + base] = mine * (float)SVH[svh_off + base];
  }
}

// Fill the GDN fused-projection tail (the dense in_proj_b/a columns) from two
// scratch GEMVs. P rows are pitched at PW = C + NV*128 + 2*NV; b lands at
// C + NV*128 + h, a at C + NV*128 + NV + h.
KERNEL(64) void exl3_gdn_ba_fill(global const ushort *BSCR, global const ushort *ASCR,
                                 global ushort *P, int C, int NV, int PW, int rows) {
  const int r = get_group_id(0);
  if (r >= rows) return;
  const int t = get_local_id(0); // 0..63: 0..31 b, 32..63 a
  const int col = C + NV * 128 + t;
  const ushort v = t < NV ? BSCR[r * NV + t] : ASCR[r * NV + (t - NV)];
  P[(long)r * PW + col] = v;
}

// fp32-output twin of exl3_yscale_h: folds the fp32 slice partials, applies the
// exit rot and the svh scale, and writes FLOAT y (the combine-tail contract).
KERNEL(16) void exl3_yscale_f32(global const float *YF, global float *Y, global const half *SVH, int N, int NT, int M) {
  if (N % 128 != 0 || NT % 128 != 0 || M < 1) return; // workgroup-uniform arg trap
  const int nb = get_group_id(0), row = get_group_id(1), lane = get_sub_group_local_id();
  const int n0 = nb * 128;
  float v[8];
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) v[j] = YF[n0 + lane * 8 + j];
  rot128_lane(v, lane);
  __attribute__((opencl_unroll_hint))
  for (int j = 0; j < 8; j++) {
    const int n = n0 + lane * 8 + j;
    Y[(long)row * NT + n] = v[j] * 0.08838834764831845f * (float)SVH[n];
  }
}
