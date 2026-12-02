# HachiWare CPU reference (not a runtime feature)

This implements bounded, synthetic reference pieces from sections 7 and 16.4 of
the Sage A1.5/RX 6800 design. It does not install seams, change the service
defaults, read model state, or claim compression, quality, or throughput on Sage.

- **Calibration mechanics:** accept nonempty empirical samples with an explicit
  query-to-physical-head map; verify every supplied layer has balanced GQA;
  aggregate probability mass and record mean, max, and population variance.
  Stable ordering and same-layer anchor policy are deterministic. This is not
  the calibration dataset, model provenance schema, or a calibrated head map.
  Each entry is one already-normalized answer-span mass score for a query
  head, plus a nonzero sample count. Aggregation weights query heads equally
  within their **physical** KV group, not by their sample counts. The caller
  supplies complete layer coverage and the model's actual GQA map.

  For a calibrated Sage profile (§7.1–7.2), use a separate held-out evaluation
  set and record scoring version, sample strategy/counts, dataset/seed, model,
  tokenizer and RoPE identity. Reject missing or mismatched provenance rather
  than synthesizing scores or falling back to heuristic routing.
  `HERD_HACHI_AUTO_ROUTE` in `turboquant-kv` is **routing-control**: it compares
  runtime SCB explained variance and EB retention between two physical heads.
  It does not consume these scores, certify a calibrated map, or implement the
  paper's anchor refresh and active budget. The GPU path remains opt-in.
- **Small one-shot factor oracle:** CPU double precision, direct one-sided Jacobi
  SVD capped at 512 rows and 64 columns. Supply K (normalized pre-RoPE) and V
  (original domain) as separate token-aligned matrices with SCB columns in
  physical-head order. Fit separate ranks, retain orthonormal A and singular
  values in B, and reconstruct only the requested head slice. This intentionally
  cannot run at Sage geometry. It is not the GPU INT8 factor format, ROCm
  solver, streamed large-context factorization or compression implementation.
- **Active and EB rows:** carry original logical positions explicitly. The SCB
  reference reconstructs each selected row, then applies a caller-supplied RoPE
  transform exactly once to K at that original position; V stays unrotated. The
  EB reference filters a shared scored order against an externally supplied
  permanent retention set. Mandatory positions cannot be cut to fit a budget.
  It does not invent substitutes for evicted entries or compute real anchor
  affinities from model tensors.
- **Lagged immutable bank:** validate a complete next bank before one locked
  compare-and-swap; readers' shared snapshots survive publication. A caller
  must provide the matching committed generation/epoch/visibility boundary.
  A stale writer, speculative boundary or changed geometry cannot overwrite
  the current bank. This CPU contract models publication at consecutive
  boundaries; full refresh intervals, device reader events, multi-sequence
  lifecycles and checkpoint/replay remain future integration work.

CTest target: `herd.hachiware_reference` with `HERD_BUILD_TESTS=ON`. Host-only
and argument-free. It checks reconstruction and orthogonality across tall, wide,
zero, rank-deficient, and seeded matrices, optimal rank-one truncation, GQA
mapping and anchor ties, synthetic positional rotation, EB identity and coverage,
and atomic publication against a simultaneous stale writer. It is not the HIP
or model acceptance gate.

## Standalone GPU routing-control measurements

On an RX 6800 (gfx1030), `herd-hachi-attention-test --bench-pre-rope` measures
SAW4 at 16,384 rows, 16 query heads, two KV heads of width 256, `n_rot=64`,
rank K/V 80/96, EB ratio 1/2, and fixed routing with energy-based EB. With the
same harness and codec objects, the one-layer seal wall-time median (four warm
trials, reusing allocations) changed from **277.163 to 265.263 ms** versus
`67e81b9`. The GPU event median per single-token attention call (six samples,
16 calls/sample) changed from **26.627 to 24.421 ms**. These are isolated
seal/decode timings, not Sage TTFT, service decode throughput, or quality.

Exact byte counts below use SAW4, the same rank and retention, 64 sink and
128 recent rows per layer, and a 2 MiB VMM chunk. The 16K payload was reported
by both binaries; the longer rows are calculated. Prefix reclaim counts only
complete chunks with a live tail beyond the seal and does not include newly
mapped graph-tail bytes or seam-owned observation storage.

| Rows | Dense payload B/layer | Sealed payload B/layer, before and after | Peak device seal workspace B/layer, before → after | Physical prefix reclaim B/layer | Net prefix savings B/layer |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 8,650,752 | 5,367,936 | 17,106,944 → 2,623,488 | 8,388,608 | 3,020,672 |
| 65,536 | 34,603,008 | 20,801,664 | 67,438,592 → 2,623,488 | 33,554,432 | 12,752,768 |
| 262,144 | 138,412,032 | 82,536,576 | 268,765,184 → 2,623,488 | 138,412,032 | 55,875,456 |

- **Storage.** An SCB row uses `rK+rV+4` bytes (INT8 codes and two binary16
  scales); an EB survivor uses 268 bytes (one packed KV head and an ID). Add
  `4D(rK+rV)+8D` bytes for FP32 bases and means and 528 bytes per exact two-head
  sink/recent row. At 16K the compact payload replaces 8,388,608 bytes of mapped
  prefix per layer. The separately recorded ten-layer result in `HANDOFF.md`
  (+28.83 MiB) is **net KV savings**, not workspace or allocation overhead.
- **One-shot seal.** For `M=N-sink-recent`, the layer uses one centered Gram
  per plane (`O(MD²)` work) and solves in feature space (`D×D`, independent of
  context length), rather than materializing an `M×M` Gram. With oversampled
  width `p`, the fixed-count subspace solver costs `O(D²p+Dp²+p³)`; the Gram
  slab does not split the fit or change the global centering. Only the Pre-RoPE K
  staging term changes from `4MD` to `4D min(M,2048)` bytes. Scratch is reused
  across Gram, EB and projection; EB still needs one FP32 score per middle row
  and, with observations, small tiled softmax statistics (not a query-by-row
  matrix). Host EB selection partitions once and sorts only survivors.
- **Factorized decode.** Compute `q·B` once over NoPE; each middle row then costs
  `O(rK + n_rot·rK + rV)`, not `O(D(rK+rV))` for reconstructing both vectors
  per row. The RoPE score covers exactly `[0,n_rot)` at the original position.
  Value factors accumulate in registers; a single `B_V` reconstruction is
  applied after the SCB softmax. Decode still scans the SCB middle and the EB
  survivors; it is not the paper's anchor-budgeted active-bank decode.
- **Physical reclaim.** On the same GPU, `herd-vmm-kv-plane-test` observed an
  exact 12,582,912-byte `hipMemGetInfo` gain for a six-chunk punch. The
  SAW4/Turbo4K3V/Turbo3V cases check unaligned boundaries, including a row
  straddling a chunk, and require remapped bytes to read as zero without
  disturbing the still-mapped side.
