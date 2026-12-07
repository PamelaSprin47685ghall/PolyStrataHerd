# turboquant-kv — Turbo3 V cache + Q8_0 K cache

L2 feature module. It keeps the attention caches of Qwen3.6-family models
(`qwen35moe`) in a smaller form: the keys stay Q8_0, the values become Turbo3.
The module is off by default and is only armed when every condition below holds;
it never half-arms.

## Build and mount

```sh
cmake --preset wip-sage
cmake --build --preset wip-sage
HERD_MODULES=turboquant-kv HERD_TQ_KV=turbo3v HERD_SEAM_TRACE=1 ./build/wip-sage/upstream/strata-poly --help
HERD_MODULES=none ./build/wip-sage/upstream/strata-poly --help
```

The seam count is configuration-dependent: 0 when unarmed, 11 for the base
layout, 13 with BFLA, and 14 with Hachi. Earlier revisions can report 12;
do not treat a fixed count as the contract.

```cmake
herd_declare_feature(turboquant-kv
    OPTION HERD_FEATURE_TURBOQUANT_KV
    DEFAULT OFF
    SUMMARY "Turbo3 KV cache for Qwen35 on HIP"
    OBJECTS src/seams.cpp src/turbo3.hip src/attention.hip src/attention_overhaul.hip
    PRIVATE_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR}/include
                         ${HERD_UPSTREAM_ENGINE_DIR}/src/poly
                         ${HERD_UPSTREAM_ENGINE_DIR}/include
    LINK_PRIVATE strata_hip_runtime
    HOOK_UPSTREAM_TUS src/poly/qwen35.cpp src/poly/engine.cpp)
```

The module is an `OBJECT` library: it takes effect through linker sections only.
Nothing links `roc::hipblas` — the own GEMM path does not need it.

## HIP armed conditions (fail-closed)

`open_turbo` and `alloc_caches` assert all of these; any mismatch throws
`std::runtime_error` and the process refuses to run rather than falling back
silently:

| condition | value |
|---|---|
| `--kv` | must be `q8_0` |
| `general.architecture` | must be `qwen35moe` |
| engine type | must be `dynamic_cast<Qwen35*>` |
| `head_dim` | must be 256 |
| `n_kv` | must be > 0 |
| `n_head % n_kv` | must be 0 |

### CUDA model compatibility

`HERD_TQ_KV=q4kv` is an Inkling-only diagnostic layout with Q8_0 K and
Q4_K-format V (256 values per 144-byte block). It requires `--kv q8_0`, an even number of
KV heads and cannot be combined with BFLA or Hachi. On the fixed 40-row Inkling
samples it passed the 4k and 65k logits quality limits, but remains refused by
`strata-poly`: these samples alone do not establish production quality or
performance. Use `HERD_TQ_KV=none` for native KV. See `HANDOFF.md` §5.5.

`HERD_TQ_KV=turbo4v` is an Inkling-only diagnostic layout (Q8 K and Turbo4 V).
It is refused by the service because its 65k real-model top-1 quality gate failed;
it also cannot be combined with BFLA or Hachi. Use `HERD_TQ_KV=none` for native KV.

CUDA `strata-poly` refuses `turbo3v`, `turbo4k3v`, and `saw4k4v` for Qwen4
(`qwen4exp`) with resident `--kv q8_0`: all three failed the real-model logits
quality gate. Use `HERD_TQ_KV=none` for native Q8_0. FP16, Q4, BasinKV, and
streamed KV continue to use their native paths. The compressed dense and QSA
paths remain available only in the dedicated test and `poly_logits_dump`
diagnostic executables. With `--no-graphs`, the diagnostic can also run BFLA
prefill and two-KV-head Hachi decode on causal dense text attention. It keeps
QSA-selected rows, image prefixes, batched rows, and speculative windows on
the existing compressed attention paths. The diagnostic can opt into cold-page
reclamation with `HERD_QWEN4_HACHI_VMM=1`, `HERD_HACHI=1`, growable resident
compressed KV, `--no-graphs`, and a single card without batching. It retains an
exact host copy of evicted rows for archive and restores it before sparse QSA
or speculative reads. It only releases whole pages when both KV heads have
retained banks and release exceeds their size. This does not bypass the quality
gate. See `HANDOFF.md` §5.5 for the measured limits.

CUDA `strata-poly` also refuses all three layouts for Sage (`qwen35moe`), including
with LeapQuant enabled. Set `HERD_TQ_KV=none` to use native KV; LeapQuant can still
be selected independently. Standalone `saw4k4v` failed the short-sample mean-KL gate;
`saw4k4v` with LeapQuant passed that sample but failed at 2,384 prompt tokens.
Sage CUDA has no qualified lossless Hachi cold-page reclamation path: requesting
`HERD_SAGE_HACHI_VMM=1` is explicitly refused, including in the diagnostic
executable. Growable KV reservations and startup expert slots are not evidence
of physical cold-page release. Sage CUDA also explicitly refuses `HERD_BFLA=1` and `HERD_HACHI=1`, separately
or together: both failed the full-vocabulary quality gate against the same SAW
layout at 2,384 prompt tokens, and the combination with LeapQuant failed
against SAW + LeapQuant. To use native KV, leave both providers off and set
`HERD_TQ_KV=none`. The layouts and providers remain available in the test-only
`herd-cuda-turboquant-diagnostic` binary; this is not a service override and
does not change Inkling CUDA or HIP support. At `--max-context 262144 --batch 2`
on the RTX 3070 Ti, the diagnostic layouts start with 125, 73, and 176 fewer
resident expert slots than native Q8_0, respectively. Their separate KV planes
round up to CUDA mapping pages at startup despite using fewer bytes per token.
This is a startup measurement, not full-context generation or capacity
validation. See `HANDOFF.md` §5.5 for the separate quality and capacity results.

Inkling compresses full-attention visits only; its sliding-window rings still
use `--kv` and its short-convolution state stays native. For the diagnostic
service executable built with tests and attached seams, select the qualified
sample combination with `HERD_MODULES=turboquant-kv HERD_TQ_KV=saw4k4v
HERD_BFLA=1 HERD_HACHI=1` and `--kv q8_0 --no-graphs`. This is
`herd-cuda-turboquant-diagnostic`, not the production `strata-poly` service;
the latter still rejects the compressed layout and providers. The fixed 4k and
65k teacher-forced samples pass the stated quality limits, but Hachi retains
518367–524219 of 524288 compressed keys per 65k visit and its retained banks
map 36–38 MiB per visit. This is not a demonstrated compression benefit, graph
capacity result, or production performance qualification. Turbo3V and
Turbo4K3V remain rejected in the production service. See `HANDOFF.md` §5.5.
Upstream batch gates
still apply (in particular, `q8_0` and `q4_0` do not admit Inkling batching).
`STRATA_KV_INT8` with native Q8_0 scores cannot be combined with compressed KV.

LFM2 MoE (`lfm2moe`) requires `--kv q8_0`, 256-wide heads and at most eight
query heads per KV head. In particular, 128-wide LFM2 models are rejected before
KV allocation. Use `HERD_TQ_KV=none` to run these unsupported configurations
with native attention instead. Compressed LFM2 checkpoints must be restored
with the same layout, not as native Q8_0 checkpoints.

## Source layout

| File | Owns |
|---|---|
| `src/seams.cpp` | base and optional seams; cache allocation, attention and checkpoint integration. |
| `src/turbo3.hip` | Turbo3 V encode/store/gather: `alpha_ls` row scale, ±1 sign tables, WHT128, 8-level Lloyd-Max. 50 B / 128 values. |
| `src/gemm_turbo3.cuh` | Verbatim copy of upstream `hip_prefill_gemm.cuh`; only the A-operand load changes (`ra[i] = centroid[q] * norm`, rotated domain, no WHT). |
| `src/attention.hip` | Decode fast path: `ov_score_fast` / `ov_softmax_fast` / `ov_value_fast` + `inverse_wht_rows`; `ov_split` / `ov_merge` for long context. |
| `src/attention_overhaul.hip` | `attend_prefill_turbo3` GEMM prefill, `attend_seqs_turbo3` + `ov_split_seqs` / `ov_merge_seqs` (batched multi-sequence), `ov_merge_core`. |
| `tests/` | CPU float64 oracle and the contract tests. |

`src/attention_overhaul.hip` is in the `OBJECTS` list and is compiled as HIP
(`set_source_files_properties(... PROPERTIES LANGUAGE HIP)`); leaving it out of the
list breaks the overhaul test with `undefined symbol: inverse_wht_rows`.

## Row layout

`width = n_kv * head_dim = 2 * 256 = 512`.

| part | bytes per row | layout |
|---|---:|---|
| K | 544 | **two allocations**: `k_codes` 512 B int8 + `k_scales` 32 B FP16 (Q8_0), `kv_rs_ = 0`, non-strided — the upstream `qwen35.cpp:255-266` shape |
| V | 200 | `width/128 * 50` (Turbo3, 50 B/128 values) |
| K+V | 744 | |

The split K layout is not cosmetic: a single 544 B interleaved row makes
`strided = kq8.rs || kq8.ss || vq8.rs || vq8.ss` true and closes both the `own`
and the `f32` fast paths in `attend_batch`.

Full-attention layers = 10. At a 262144-token context the caches take
`744 * 10 * 262144 = 1.82 GiB`, against `1088 * 10 * 262144 = 2.66 GiB` for a
Q8_0 K and V pair. Both numbers are arithmetic from the row layout, not
measurements. Measured at load: `expert_slots` 10187 vs 10179 (**+8**).

## Which kernel path runs when

| Situation | Path |
|---|---|
| short prompt, `tokens >= 2` (prefill) | `attend_prefill_turbo3` → `gemm_q8<true>` for K, `gemm_turbo3_values` for V, one deferred inverse WHT in `ov_finish` |
| per-token decode | `ov_score_fast` + `ov_softmax_fast` + `ov_value_fast`, one `inverse_wht_rows` |
| long context | `ov_split` (64 splits max, target 32) + `ov_merge` (`__shfl_xor` single-warp reduction) |
| `--batch 2` with two live slots | `attend_seqs_turbo3` + `ov_split_seqs` / `ov_merge_seqs`, `grid.z = seqs.n` — **wired, never yet reached by a production benchmark** |
| cold ring segment | `kv_ring()` + `acct_chunk` / `attend_chunk` |

## Seams

The base has 11 upstream seam sites (`origins[11]`); optional BFLA and Hachi
add shared copy and teardown hooks, and Hachi adds a head-key hook.

| seam | upstream site |
|---|---|
| open | `Engine::open` |
| alloc_caches | `Qwen35::alloc_caches` |
| attn_store | attention store |
| attn | attention |
| attn_block_pass | block pass |
| attn_rows | row attention (`--batch` path, grouped by `seq_buf`) |
| card_row_bytes | row-size query |
| save_card_rows | device -> host |
| load_card_rows | host -> device |
| load_extra | extra load |
| prefetch_layer | empty by design: copies run on the compute stream and never enter the upstream Q8 staging buffer |

## Diagnostics (test-only builds)

Available only when the module is built with `HERD_TURBOQUANT_TEST_DIAGNOSTICS=1`:

- `HERD_TURBOQUANT_DIAG_V=1` — prints `layer/pos/relative_l2/cosine`; requires graphs off.
- `HERD_TURBOQUANT_DIAG_Q8=1` — makes V use Q8_0 (544 B/row) as a precision control.

Neither is a product switch.

## How to measure

There is no benchmark script in `tools/`. Drive the engine directly and timestamp
every output line.

1. **Encode a real prompt with the offline tokenizer, never arbitrary ids.** Arbitrary ids
   send the model into a degenerate loop, the routed experts collapse onto a few cached
   ones, and decode looks 2.5x faster than it is (measured: 179 vs 70.5 tok/s on the same
   binary and flags).
   ```sh
   PYTHONPATH=third_party/upstream/terminal/tools python3 -c "import sys; sys.path.insert(0,'third_party/upstream/terminal/tools'); from strata_tokenizer import Tokenizer; t=Tokenizer.from_dir('runtime/sage-a1p5/tokenizer'); print(','.join(map(str,t.encode('Explain why a B-tree keeps its height logarithmic, and how a split propagates to the root.'))))"
   ```
2. **Start the engine under the pinned ROCm environment.** A non-privileged shell cannot
   open `/dev/kfd`; go through `sudo -n -u kunweiz` and keep the ROCm paths.
   ```sh
   sudo -n -u kunweiz env ROCM_PATH=/opt/rocm/core-10.2 \
     LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib HIP_VISIBLE_DEVICES=0 \
     HERD_MODULES=turboquant-kv HERD_TQ_KV=turbo3v HERD_SEAM_TRACE=0 \
     ./build/wip-sage/upstream/strata-poly --serve \
     --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
     --max-context 524288 --batch 2 --kv q8_0 --vram-reserve-mib 1024
   ```
3. **Single stream**: write `GEN 512 <ids>` and timestamp every `T <id>` line. Report the
   mean, p50 and p95 of all 511 intervals, decode tok/s from
   `(tokens-1) / (t_last - t_first)` (line buffering makes per-line deltas bimodal: a burst
   arrives in one read), and the peak of `/sys/class/drm/card1/device/mem_info_vram_used`.
4. **Two streams — only `BGEN` is concurrent.** Two `GEN` lines are served one after the
   other; that is a serial pair, not a batch. For real concurrency send
   `BGEN <slot> <max_new> <ids>` back to back for slots 0 and 1, then read
   `BT <slot> <id>` / `BDONE <slot> <produced> <finish> <ms>`. `BADM` is **engine output**;
   a client that sends `BADM` gets `ERR expected: GEN <max_new> ...`.
   Driver: `/tmp/tqbench/bench_badm_dual.py` (see `MEASUREMENTS.md`).
5. **Always report `uniq`, the best period and whether the first 8 tokens are bit-identical**
   next to tok/s. The model's own copy predictor accepts degenerate drafts, so a
   self-reported tok/s can be pure fiction (historic 152.9 tok/s with a perfect period-55
   loop, 408 of 414 drafts accepted).
6. **`rocprofv3`: send `QUIT`, then `p.wait(timeout=60)`.** A SIGTERM leaves rocpd
   unflushed and the database has 0 dispatches.

Results live in `MEASUREMENTS.md`; test status in `VERIFICATION.md`.
