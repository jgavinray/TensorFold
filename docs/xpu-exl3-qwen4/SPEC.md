# EXL3 Qwen4-35B-A3B on Intel Arc Pro B70 (TensorFold XPU)

Branch: `xpu-exl3-qwen4` (cut from `main` @ `4f36a3be7`, 2026-12-16).
Target: serve `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB` (and v1-24GB) on one B70,
512K-token FP8 KV, `mul1` codebook, mixed widths 2..8 halves (incl. 4.0 bpw).

## Why

You asked for Qwen4-35B-A3B EXL3 4.0 bpw + 512K KV on a B70. No engine serves
that today: ExLlamaV3 is CUDA/ROCm only, and TensorFold's XPU path admits only
`mlx_q4`, `fp8`, `tfq` (`xpu_shape.zig:6`) with a 262,144-token serve cap. This
spec closes that gap inside TensorFold, where every prerequisite already exists
on the same repo.

## What already exists (evidence)

| Asset | Location | State |
| --- | --- | --- |
| Bit-exact EXL3 reference decoder + oracle tests, 27 codebook/width combos | `zig/src/core/exl3_format.zig` (449 L) | On main, upstream-owned |
| EXL3 OpenCL decode GEMV kernels for Xe2 (mul1) — fp32 probe + fp16 forward twins, Hadamard fused, dequant path | `origin/xpu-exl3-eaq: zig/kernels/xpu/qwen27/exl3.cl` (338 L), `exl3_h.cl` (526 L) | **Proven on this B70 pair, Oct 2026, "stock EXL3 packs end-to-end" (commit `b76c9b558`)** |
| XPU loader admission for EXL3 (mixed bits per fused part, dense a/b gates, trellis head, refusal naming) | `origin/xpu-exl3-eaq: zig/src/xpu/load.zig` (+258 L), `exl3_model.zig` (254 L), `forward_exl3.zig` (209 L) | Same branch; wired to the retired `qwen27` runner |
| fp64 fidelity sites + teacher-forced receipts for EXL3 on XPU | `origin/xpu-exl3-eaq: zig/src/xpu/fp64_ref.zig` (+383 L) | Same branch |
| Qwen4-35B-A3B shape on the flashnext XPU engine (`FN_SHAPE_35`: D 2048, 256 experts, MoE 512, wide 8192) | `zig/kernels/xpu/flashnext/fn_q4_fast.cl:8-22` | On main, serving FP8/MLX4/TFQ today |
| TP=1/2/4 XPU machinery, DPAS kernels, KV pool, prompt cache, MTP draft on XPU | `zig/src/families/flashnext/xpu_*.zig` (14.3K L), `fn_dpas.cl` | On main |
| Qwen4 EXL3 checkpoint reader (trellis/suh/svh/mul1-mcg markers, sidecar n-gram, K4/K8 golden gates) | `zig/src/families/qwen4/exl3_checkpoint.zig` (106 L) | On main, CUDA/Metal consumers |
| Metal + CUDA EXL3 serving of `qwen4_moe` | `zig/src/families/qwen4/metal_exl3_nax.zig` (35.8K), `cuda_exl3.zig` (308 L) | On main — the cross-check oracle for numerics |

So the honest estimate is not "write an EXL3 backend" (2–4 weeks). It is
"re-base the proven Oct EXL3 XPU kernels from the retired qwen27 runner onto the
flashnext XPU engine, then extend to qwen4_moe's MoE expert path." That is
nearer 3–7 focused days for decode-first serving, with the MoE grouped-expert
kernel as the one genuinely new piece.

## Checkpoint facts that shape the work

From `Mia-AiLab/Qwen4-35B-A3B-EXL3-v2-24GB`:
- `model_type: qwen4_moe` / `qwen4_moe_text` (NOT `qwen4_exp` — the flashnext XPU
  family's type). `config.zig:88-92` already parses both; the flashnext XPU
  admission gate does not admit the moe type yet.
- `quantization_config: {quant_method: exl3, head_bits: 6, mtp_bits: 4,
  codebook: mul1}`; per-tensor widths are mixed (read from each tile's
  `16 * bits` word count, never from config — `exl3_format.zig` trap #1).
- Tensor layout: `model.language_model.layers.N...` with `.trellis/.suh/.svh/.mul1`
  groups; 31,759 trellis tensors + 96,259 plain. The flashnext XPU loader reads
  `language_model.model.layers.N...` (`xpu_load.zig:516-550`) — a prefix map is
  needed (qwen4 family's reader already canonicalizes these names for CUDA/Metal).
- n-gram: separate `ngram_embedding.safetensors` sidecar (v2 packs it quantized);
  `exl3_checkpoint.zig` sidecarMetadata admits K4/K8 only.
- Vision tower ships at source precision (0.83 GiB) — skip, as the Oct loader did.

## Session 11 status (the NaN hunt: suh NaN entries + the f32 yscale split)
- The out_proj rank-slice is host-proven EXACT (XPU_OUTPROJ_AB: 46294 elements, 0 mismatches) AND the device chain is proven EXACT for its config (the extended oracle: bf16 AND f32 yscale, 0 off, worst rel 0.000000, k=2048 n=2048 halves=10).
- The engine's suh view for the out slot carries 2 NaN f16 entries (both ranks, identical views); the pack's z/out_proj suh arrays hold NaN bit patterns and 65k f16 magnitudes per the file scan.
- The engine's NaN: the out slot's yf is NaN at TP=2 while the SAME fixture passes the oracle. The unexplained split: the f32 yscale FAILS the oracle check on the HEAD config (halves=12, N=128) while passing on the out_proj config (halves=10, N=2048) - the f32 yscale kernel's behavior depends on the config; the head slot uses the bf16 yscale (unaffected), so the engine's out-slot NaN points at the f32 yscale or its launch args at TP=2 (pitch/NT/staging) - the oracle-vs-engine delta is now down to the launch context.
- Tooling added: XPU_SLOT_DUMP (per-launch xt/yf checksums), XPU_DUMP_GOUT, gather/ktile checksums, the suh NaN scan.

## Session 10 status (TP=2 loader complete; runtime reduce suspect pinned)
- TP=2 loader: per-component GDN qkv sub-parts (q|k|v full bases), rank-sliced in_proj_a/b, flexible suh/svh handling, head per rank, trellis n-tile axis slicing (tr is [k/16][n/16][words]). Both ranks load all layers (10.9 GiB/rank). TP=1 green (fallback path unchanged; smoke tokens identical).
- TP=2 runtime: forwardPass completes; layer trace (XPU_TP2_TRACE) shows a.h row 0 IDENTICAL across all layers on both ranks (2e54fae2...) while TP=1 drifts normally - the layer contributions never reach a.h. All writers (attn/GDN out via outputPartialsSlot f32, moe combine_pair) route f32 into the comm send bufs per code; the remaining suspect is the comm step/ring-slot pairing between the writers' currentSendBuf and allReduceF32's internal step (an extra currentSendBuf call anywhere in the exl3 dispatch desyncs the ring). Next: audit every currentSendBuf call site in the exl3 path against the mlx call order.
- New tooling: XPU_TP2_TRACE (per-rank a.h + branch digests after attention finish), XPU_TP2_PROBE (head shard digests).
- REFINED: h0 and br0 are CONSTANT across layers at TP=2 (34f70fd4/7b4c52ce at l=1,2,8...) - the attn/moe branch contributions are identical every layer, so the reduce+hcReadout overwrite a.h with the same value instead of accumulating residuals. The per-layer slot selection looks correct (per-layer lw.exl3_out); the next check is whether the f32 yscale actually READS the per-layer part descriptors or a cached first-layer set (the launch args pipeline), i.e. whether slotInto's per-layer launches see per-layer tr/suh/svh device pointers.

## Session 9 status (state race FIXED; TP=2 in progress)
- The cross-cycle divergence is SOLVED: stale pm/pl sparse-attention partials read before fully written; reset now zeroes pm+pl by default (XPU_ZERO_QSAP=1). The twice-receipt is byte-identical across cycles and processes; every sliced sweep trial (2048..256) equal=true across runs.
- New permanent tooling: stateDigest (82 per-rank buffer checksums, XPU_STATE_DIFF=1), the XPU_ZERO_* bisect gates, fn_qsa_select/fn_qsa_topk512 identity-write fix, XPU_TP2_PROBE head-shard digests.
- TP=2 512K: loader flexible slicing landed (suh full-width sliced per rank; svh rank-local or full), the head slot now builds on every rank. Remaining: TP=2 produces NaN activations from layer 0 (both ranks). ROOT CAUSE IDENTIFIED: the GDN/attention fused slots slice the pack's FULL-width svh with contiguous [rk*n, (rk+1)*n) ranges, but the pack's row order is per-component full-width (q[0,1024) | k[1024,5120) | v[5120,6144) for in_proj) while the engine wants each rank's NON-CONTIGUOUS component slices (rank 1 = q[512,1024) + k[2560,5120) + v[5632,6144)). The fix is a per-part row-range mapping in uploadExl3Slot (part list carries each component's full-width row base and the rank's sub-range) - a self-contained next-session task; the head/out_proj/shared slots are already correct under the flexible slicing.
- The 256-row unsliced prefill still returns -inf logits (prefill-wide chain issue, known); the sliced path is the validated route.

## Status (2026-12-15, first working session)

| Phase | State | Evidence |
| --- | --- | --- |
| 0 — Oracle | **DONE, PASS on-device** | `tf-xpu-exl3-oracle`: fn_exl3.cl decode GEMV vs fp64 host oracle on the real layers.0 expert-gate tile of the v2-24GB pack — 512/512 values, worst relative error 0.000000, on the B70 through Level Zero |
| 1 — Admission | **DONE** | `.exl3` format in `xpu_shape`, checkpoint admission over real safetensors headers (30,720 trellis groups), n-gram sidecar v1 header contract, `--check-checkpoint` receipt printed |
| 2 — Decode | kernels ported + compiling both shapes; forward modules remapped AST-clean; runner admits the format | dense-projection dispatch into batch_forward is the remaining mile |
| 3 — Experts+MTP | not started | |
| 4 — Serve 512K | gate opened at 262K; cap lift pending | |
| 5 — Bench+PR | not started | |

Environment note: the host Level Zero loader/driver pairing rejects every driver
through `zeInit` (0x78000002) while the identical stack works inside the
`tf-xpu-exl3` container on the same card; all device work therefore runs in that
container. Host loader setup is tracked as environment debt, not kernel debt.

## Phases

Each phase ends in a green check before the next starts (sequence-verifiable
units). Nothing opens the serve path until Phase 3 passes its receipts.

### Phase 0 — Base and oracle (half day)

- Branch `xpu-exl3-qwen4` (done: created).
- Port the oracle test: decode one real 128×128 mul1 tile from the v2-24GB
  checkpoint with `core/exl3_format.zig` against the Oct `exl3.cl` decode path
  compiled standalone (no engine), on-device. The Oct branch's
  `exl3_projection_oracle.zig` + `exl3_ngram_fixture` pattern carries over.
- **Accept:** on-device tile decode bit-equal to the CPU oracle, print as
  receipt. `zig build xpu-tests` green.

### Phase 1 — Checkpoint admission on XPU (1 day)

- Add `exl3` to `xpu_shape.zig` `Format` (4th variant) with a
  `MatrixSpec` table per fused part (mixed widths allowed; the Oct loader's
  part-table pattern ports as-is).
- Prefix map `model.language_model.*` → the flashnext loader's
  `language_model.model.*` in one place (`xpu_checkpoint.zig`).
- Reject-with-name for: non-mul1 half-bit widths outside 2..16 halves, missing
  suh/svh, qwen4_exp-type confusion, vision tensors (skip list), non-mul1/mcg
  markers.
- **Accept:** `--check-checkpoint` on the downloaded v2-24GB prints the full
  part inventory (bits per part, head 6, mtp 4) and refuses cleanly on a
  corrupted tensor. Existing mlx/fp8/tfq paths still pass their tests.

### Phase 2 — Decode path on the 35B shape (2–3 days)

- Bring `exl3_h.cl` (fp16-output decode2/t1/dequant128) into the flashnext
  kernel image as a new `fn_exl3.cl` include; register blobs in
  `kernels.zig`; keep the file's own ocloc flags (no `-cl-intel-256-GRF-per-thread`
  — the Oct header documents why: 88-register DPAS tile).
- Wire `forward_exl3.zig` into `xpu_forward.zig`'s dispatch behind the new
  format; dense projections first (QKV, HC down/upmix, router, shared expert,
  LM head via trellis head path at head_bits 6).
- Re-use the engine's existing DPAS3 GDN prefill, QSA, logits, topk kernels
  unchanged — they are format-blind.
- **Accept:** single-stream greedy decode on B70, `--teacher-forced` receipt:
  token IDs byte-equal to the Metal engine's output for the same prompt set
  (Metal is the on-repo oracle; CUDA if available). Log tok/s.

### Phase 3 — Routed experts + MTP (2–3 days)

- The one new kernel: grouped routed experts from EXL3 tiles. The Oct branch
  never needed it (27B is dense). Port the Metal `experts_exl3.metal` +
  `metal_exl3_nax.zig` route/rotate/gather contract into the XPU MoE slot
  structure (`fn_moe_head.cl`'s `moe_compact` → expert slot kernels), per
  (token, expert) pair, rows via the existing 8-row row-walk pattern.
- MTP head: mtp_bits 4 from the checkpoint; the XPU engine's MTP drafter
  (`xpu_engine.zig` `mtp: true`, `mtp_drafts 6`) loads it through the same
  EXL3 path; PLE n-gram sidecar loads through `exl3_checkpoint.sidecarMetadata`
  (K4/K8 only — the v2 sidecar must be one of those, verify at download).
- **Accept:** teacher-forced equality vs Metal on a 64-prompt set including
  tool calls; MTP acceptance length logged; `--verify-pack` receipt.

### Phase 4 — Serve, 512K KV, concurrency (1–2 days)

- Lift the serve context cap: the 262,144 cap lives in the XPU serve admission;
  make it checkpoint-`max_position_embeddings`-aware (1,048,576) with an
  explicit VRAM feasibility gate (KV math: 10 full layers × 2 kv-heads × 256
  dim × 1 B fp8/token = 10 KiB/token → 512K = 5.0 GiB; refuse at launch when
  weights+KV+vision exceed the 0.94-util budget, printing the arithmetic).
- FP8 KV flag through to the attention path (the XPU attn kernels are
  dtype-parameterized already; verify, don't assume).
- **Accept:** `serve --context 524288` starts on one B70 with the v2-24GB
  checkpoint, health endpoint green, one 512K synthetic-prompt TTFT receipt,
  128K×6 and 256K×3 concurrency smoke tests pass.

### Phase 5 — Bench + landing (1 day)

- Benchmark per the repo's own contract: same-machine side-by-side vs the FP8
  path on this card, 0.5k–256k prompts, greedy, median of 5; prefill, decode,
  TTFT. Record against the Oct branch's EXL3 GEMV numbers as sanity.
- CHANGELOG line, THIRD_PARTY_NOTICES ExLlamaV3 entry (already present,
  extend), PR up.

## Total estimate (evidence-based)

- **Decode-first serve: 3–4 days.** Critical path = Phase 2's flashnext
  integration; the kernels themselves are proven on this exact card model.
- **Full (MoE experts + MTP + 512K): 7–9 days.** Phase 3's grouped-expert
  kernel is the largest single unknown (~1.5–2 days) — it is the only piece
  with no Oct-branch precedent on XPU, but has two complete reference
  implementations on the same repo to port from and an oracle to verify
  against.
- Risks, named: (1) flashnext engine's fused-step kernels assume affine
  weight layouts in 3 places — the fused HC sublayers (`fn_fuse_fast.cl`)
  need an EXL3 branch or a non-fused fallback path; (2) mixed-width tensors
  defeat kernel specialization — the Oct loader's part-table dispatch is the
  mitigation, at some launch-overhead cost vs FP8; (3) Trellis decode at 4 bpw
  will land well below the FP8 path's tok/s — expect roughly DRAM-bound
  ~55–70% of FP8 throughput per the Oct branch's measured decode rates.

### Session 3 status (Dec 15)
- Ops dispatch, dev slot table, kernel handles, per-part staging, the PLE exl3 gate, and fp16 glue conversion all landed (commits 29dbd8928..efd921fd1).
- The serve smoke loads every dense/attention/HC/router tensor on-device and stops at a named `Exl3RoutedExpertsPending` gate: the routed experts ship as 256x3 per-expert trellis groups that only Phase 3's grouped kernel can run.
- Two image facts pinned down: `fn_moe_combine_pair`/`fn_split_columns` are FP8-guarded (duplicated into fn_exl3.cl with SHAPE_35 fallbacks), and flashnext_fp8.bin builds only under -Dxpu-qwen4-fp8-experimental — never open it from the exl3 path.
### Session 4 status (Dec 15, later)
- The full checkpoint loads (21.9 GiB resident, 24s warm-cache load), and the grouped routed-expert kernels exist and are wired end to end: moeRank branches for exl3, the shared expert rides a synthetic one-expert compaction, the combine tail stays format-independent.
- Loader additions: per-layer-kind slots (GDN vs the every-4th full-attention layer), the top-level lm_head trellis slot, per-expert concatenated trellis buffers + 12-int offset tables, fp16 glue conversion at every remaining site, and a zero-fill PLE n-gram gate.
- Open fault (LOCATED): the device fault (0x70000001) is `fn_router_dpas_1` — the 257-row packed-router kernel at grid 17x1 — found with the new XPU_DEBUG_SYNC=1 per-launch sync-and-report mode. It fires before any exl3 chain kernel runs, and it persists with the head/moe paths skipped, so it is upstream of everything exl3-specific. The flashnext35 image has no mlx_q4 35B checkpoint on this host to A/B against, so the fault may predate the exl3 path entirely (this host has never run a full flashnext35 forward). Next session opens by validating fn_router_dpas_1 standalone (oracle-style harness: known W/X, one launch, sync) and only then the exl3 chain dtype question (chain reads X as fp16, a.mixed is bf16 — a numerics decision, not the fault).
### Session 5 status (Dec 15, evening)
- END TO END: the 35B EXL3 forward runs on one B70 - 32-token prefill (421 tok/s), decode 33 tok/s, 128K-context bench healthy (21.6 GiB resident, prefill 971 tok/s).
- The device fault is root-caused and fixed: it was never the exl3 chain - the q4fast/prefillfast kernels were reading the dense mixer and dense projections as MLX-Q4 packed. Dense mixers now route through fn_ultra_hc_down/upmix (compiled via the new FN_ULTRA_HC define), dense projections fall back to fn_ultra_dense, and q4fast/prefillfast stay off for exl3. fn_router_dpas_1 validated standalone (tf-xpu-router-oracle PASS, 0 off).
- XPU_DEBUG_SYNC=1 (registered env rule) names the faulting kernel per launch - kept as a permanent tool.
- MTP: fc projections load via host dequantization (uploadFullExl3HostDequant); the MTP block itself stays off for qwen4 by design (DFlash2 drafter, no drafter checkpoint on this host). The ngram sidecar (128 x 1.25M trellis rows) is a scoped sub-project; PLE runs zero-filled meanwhile.
- Teacher-forced 32-step receipt recorded (docs/xpu-exl3-qwen4/tf-64-exl3-b70.txt) for A/B vs a reference engine; whole-number logit spacing flagged for that review.
- P4: the 262K cap is now a VRAM gate (static per-token state math). 512K correctly REFUSES on this card class (KV arithmetic exceeds 2x24GB with 19GiB weights) - the spec's "gate it, don't promise it" held. 128K/262K verified healthy.
- P5 bench vs FP8 is blocked on artifact: no FP8 35B checkpoint exists on this host.
- Sweep found a real chunking bug: chunk=2048 decodes equal across trials, chunk=1024 diverges (ChunkSweepTokenMismatch). The exl3-path suspect list: per-part staging reuse across chunk boundaries, or the GDN chunked-front interaction. This is the next session's opening task, before any concurrency claim.
- Blocked on artifact: the DFlash2 drafter checkpoint (no dflash2 draft for the 35B on this host) and an FP8 35B reference checkpoint (P5 and an FP8 35B reference checkpoint (P5's side-by-side). The ngram sidecar gather (128 shards x 1.25M trellis rows, head_offsets/head_vocab_sizes mapping) is scoped as its own sub-project.
- RECEIPT DIGEST SUPERSEDED: the old digests (67608b8f..., top 19664 margin 128) were the PROJECTION-LESS model (every layer projection silently skipped at prefill). With the real chain running, the 8-step receipt digest is 02e8c3f83a70cf99 (top 26232, margin 16, label_logit -0.000001). All prior digest fixtures are historical only. The tokens changed across the board (smoke: 14440... not 5474/19664) - the model finally computes real attention and GDN contributions.
- Prefill cost: the per-row chain is launch-bound (35.8 tok/s at 32 tokens, ~6.7 s at 256 rows). The Phase 2 wide kernel (multi-row decode) is the performance follow-up; correctness comes first.
- SWEEP DIVERGENCE (final isolation this arc): fixed-token decode cycles are clean (1235 and 19664, twice, identical digests); the divergence requires the VARIED self-fed sequence (32 argmax tokens). Constant-token 32-step cycles + reset are clean, so it is not cycle order or decode length - it is token-sequence content. Next arc opener: a reset-state memory diff (dump every device buffer after reset in cycle 1 vs cycle 2 under a varied self-fed sequence and diff) - the remaining unrestored byte will name itself.
- DECODE DETERMINISM (resolved for fixed feeding): XPU_TEACHER_TOKEN=t decodes with one fixed token - steps 0/1/2 byte-identical across runs (1ec603c8 / e80d5095 / 1acd9fa4). The decode computation is deterministic under fixed feeding. The self-feed variant's tail-noise digests (stable top, varying digest with the SAME prefill state) remain unexplained and are suspected to be a harness artifact in the self branch's print path; the fixed-token harness is the reference tool going forward. The sweep's residual divergence should be re-tested against the fixed-token harness before reopening.
- DECODE VALUE NOISE (final characterization this arc): with the real chain, everything zeroed (seq scratch + acts at reset), and per-launch sync, the DECODE step's logit VALUES still vary run to run (argmax stable; digests differ) while PREFILL digests are byte-deterministic at any sliced width. The noise is inside the rows=1 forward computation itself - not ordering, not stale state, not the launch storm. Remaining suspects: a kernel reading device memory outside the managed buffers (contents vary per process), or a genuinely nondeterministic reduction in the decode-only kernels (fn_attn_sparse 16-wide variant, fn_router_dpas_1's R=1 path, fn_moe_compact's R=1 branch). Next arc opens with a per-kernel A/B: run the decode chain kernel-by-kernel twice in-process on frozen inputs (the oracle harness pattern) to find the varying one.
- SWEEP RACE (narrowed to large rows): with the real chain the twice-receipt is byte-deterministic across processes AND cycles (4 identical digests) - the multi-cycle race is GONE at 8-token prompts. The divergence survives ONLY in the 256-row sweep prefill (36k per-row launches, ~6.7 s): trial 2 diverges and trial 1 varies run-to-run. The per-row launch storm is both the performance problem and the divergence site; the Phase 2 wide (multi-row decode) kernel - one launch per part instead of rows*parts*3 - is the fix for both. Until then, prefillPlain can slice prompts to <=16-row passes (correct, slower) if determinism matters more than prefill speed.
- SWEEP RACE (open, REPRODUCED SMALL): XPU_TEACHER_TWICE=1 runs the receipt twice in one process - cycle 2's step-0 logits differ from cycle 1's (1728 vs 1768, different digest) with the SAME reset+prefill code. The repro is now the receipt loop, not the sweep. Cycle 1's reset+prefill is deterministic across processes; cycle 2's differs. The corruption therefore lives in device state that cycle 1's stepRow chain leaves and cycle 2's reset+prefill reads. Reset zeroes conv/state/ple_tail; NOT zeroed: kc/vc/ikc/pooled/ids/nkr/spr (all rewritten per launch in principle). Next: dump the digest right after prefill in both cycles (splits reset+prefill from the stepRow chain), then bisect the un-zeroed buffers one at a time (a.h scratch, pooled, ikc).
- SWEEP RACE (open, sharply localized): the sweep's post-prefill logits differ ACROSS PROCESSES at trial 1 (sane magnitudes, different winners; ref 47816/55031/99328 across runs) while the teacher-forced receipt — which ALSO calls e.reset() then prefillPlain — is byte-identical across runs. Prompt-dependence ruled out (XPU_SWEEP_ID_MOD=1000 still flaps). Reset-dependence ruled out (XPU_SWEEP_NORESET=1 still diverges). The one untested structural difference: the receipt never runs a SECOND cycle in-process. Next session opens with teacherForced-run-twice (or the receipt's stepRow chain replayed 8x in one process) to isolate multi-cycle state from the sweep's argmax-fed stepRow chain; a device sync before each sweep stepRow is the cheap candidate fix if it is queue depth.
- 512K CORRECTED: the original gate arithmetic double-counted the FIXED GDN state per token (it computed 2.7 TB; the real per-token state is only attention KV + indexer KV + PLE cache). True numbers: 512K needs 11.3 GiB of sequence state. TP=1 cannot host it (weights leave ~4.4 GiB free on the 24 GB card) - the refusal is correct and now for the right reason. TP=2 fits (~5.7 GiB/rank) but the v2-24GB pack is a TP=1 packing (full-width svh/suh); a TP=2 packing or per-rank slicing in uploadExl3Part is the remaining sub-task for serve --context 524288.
- NARROWED AND CLEARED (was the head-input clue): the head-projection A/B (tf-xpu-head-oracle, lm_head slice 128 rows x k=2048, halves=12) PASSES on device - 0 off, worst rel 0.000000 against core.exl3_format.dequantize. The head chain math is exact. The whole-number logit spacing is bf16 precision at ~2000 magnitude, not a bug. The remaining open question is interpretive: whether the emitted tokens are sensible needs the reference-engine A/B (no FP8 35B on this host), and the sweep run-to-run flapping needs that same A/B to interpret. The fixture (exl3_qwen4_head_slice.bin) and harness stay for regression.'s numerics (the whole-number logit spacing points at a constant-factor error in the svh exit scale or the codebook weight form). Next session opens with a head-projection A/B: run the lm_head trellis chain on device against core.exl3_format.dequantize for a small row slice (the router-oracle pattern), fix the factor, then re-run the receipt. The sweep's run-to-run flapping should fall out of the same fix.'s side-by-side). The ngram sidecar gather (128 shards x 1.25M trellis rows, head_offsets/head_vocab_sizes mapping) is scoped as its own sub-project.

## Out of scope

- Engram re-quantization tooling (v2's quantized sidecar is admitted read-only).
- GGUF or NVFP4 on XPU.
- ExLlamaV3 or TabbyAPI on Intel — dead ends, not pursued.
- 1M-token context (KV at BF16 20 GiB does not fit with 4.0 bpw weights; FP8
  1M = 10 GiB fits only if vision + MTP stay resident under 2 GiB — gate it,
  don't promise it).
