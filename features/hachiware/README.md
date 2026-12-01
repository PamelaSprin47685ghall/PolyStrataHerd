# HachiWare CPU reference (not a runtime feature)

This implements bounded, synthetic reference pieces from sections 7 and 16.4 of
the Sage A1.5/RX 6800 design. It does not install seams, change the service
defaults, read model state, or claim compression, quality, or throughput on Sage.

- **Calibration mechanics:** accept nonempty empirical samples with an explicit
  query-to-physical-head map; verify every supplied layer has balanced GQA;
  aggregate probability mass and record mean, max, and population variance.
  Stable ordering and same-layer anchor policy are deterministic. This is not
  the calibration dataset, model provenance schema, or a calibrated head map.
- **Small one-shot factor oracle:** CPU double precision, direct one-sided Jacobi
  SVD capped at 512 rows and 64 columns. Supply K (normalized pre-RoPE) and V
  (original domain) as separate token-aligned matrices with SCB columns in
  physical-head order. Fit separate ranks, retain orthonormal A and singular
  values in B, and reconstruct only the requested head slice. This intentionally
  cannot run at Sage geometry. It is not the FP16 storage format, ROCm solver,
  streamed large-context factorization or compression implementation.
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
