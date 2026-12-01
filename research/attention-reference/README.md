# PolyStrataHerd long-context research

This is an isolated, opt-in reference suite from the Sage A1.5 / RX 6800
design. The core reference targets do not register engine seams. The separately
built P1 diagnostic has private instrumentation but does not change the service
profile. Do not pass these reference directory names to the product's
HERD_MODULES selector.

| Component | Implemented here | Still required before deployment |
| --- | --- | --- |
| KV runtime contract | Checked row bounds/domain/epoch, reservation and accepted-prefix visibility, poisoned-state rejection, archive identity matching | Single live owner, device event/allocator binding, serialized archive/restore, graph and slot integration |
| SAW-INT4 | CPU rotated-domain S4 and dense reference, opt-in 256-channel H16/FP16 HIP codec and single-CTA dense reference | Engine callback and allocation coverage, recorded/batch paths, full-model quality and capacity |
| Block-sparse prefill | Deterministic causal support, paper-v2 CPU index/ranking primitives, and all-support/retained-mass differential tests | Released CUDA per-stage fixture parity, actual prefill hook and efficient HIP tile path; not a production BFLA claim |
| HachiWare | Small CPU factorization, logical position recovery, EB retained-row selection, immutable active bank publication | Sage calibration, pre-RoPE capture, bounded large factorization, multi-turn and archive evidence |
| LeapQuant | CPU INT8 boundary and rank-one journal, exact represented-state rollback, optional HIP scalar readout/materialize | Native GDN capture and state owner, quantized boundary kernels, snapshots, graph/batch integration, bandwidth and capacity |

The composed tests compare SAW dense attention against full-support
block-sparse attention on the **same** quantized K/V with causal masking,
and exercise accepted-prefix publication across a LeapQuant window boundary
without exposing rejected HachiWare rows. These are not live engine tests.

## Run the suite

CPU only (no model, upstream build, ROCm, or Dobby):

    cmake -S research/attention-reference -B /tmp/herd-attention-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
    cmake --build /tmp/herd-attention-cpu
    ctest --test-dir /tmp/herd-attention-cpu --output-on-failure
    python3 tools/polystrata_baseline_test.py
    python3 tools/bench_modules_test.py

The original attached mathematical oracle is preserved as design_oracle.py
and needs NumPy. It is an independent CPU fixture, not an implementation of
the published algorithms or the engine.

To add the two device tests on jykj, configure another directory with:

    -DHERD_SAW_ENABLE_HIP=ON -DHERD_LEAPQUANT_HIP_REFERENCE=ON
    -DCMAKE_HIP_ARCHITECTURES=gfx1030
    -DCMAKE_HIP_COMPILER=/opt/rocm/core-10.2/lib/llvm/bin/amdclang++
    -DCMAKE_PREFIX_PATH=/opt/rocm/core-10.2

Use an authorized render user and an idle card. A skipped test is not a pass.
The production build, launcher, config, and upstream submodule are unchanged.

See [BASELINE-ASSETS.md](BASELINE-ASSETS.md) for exact model and build assets,
[CALLMAP.md](CALLMAP.md) for the pinned engine boundaries and first live
acceptance, and [P0-RESULTS.md](P0-RESULTS.md) for model pilot evidence.

The separate default-off native instrumentation experiment is documented in
[P1-TRACE.md](P1-TRACE.md). Its shadows do not change the active cache.
The dedicated, separately admitted batch-zero Sage teacher-forcing experiment
is described in [P1-OWNER.md](P1-OWNER.md).
The planned independent quality panel and replay prerequisites are in
[P1-EVALUATION-PANEL.md](P1-EVALUATION-PANEL.md); the protocol is not a result.

See [P1-LEDGER-INVARIANTS.md](P1-LEDGER-INVARIANTS.md) for the host
prefix and addressing proof and the separate GPU adapter obligations.
See [P1-PROOF-BOUNDS.md](P1-PROOF-BOUNDS.md) for G64 causal and numerical
bounds and the limits of local proofs for full-model quality.

The [nested K5 design](P1-K5-NESTED-DESIGN.md) is preregistered for an
offline codec implementation and subsequent fixed-input checks. It is not
an implemented engine route or a capacity result.
