# turboquant-kv — verification status

Scope: the Turbo3 value cache for the pinned Qwen35 engine. Every row below
states what was run, or says why it was not run. No throughput number appears
here; measured numbers belong in `MEASUREMENTS.md`.

## Reproduction

```sh
cmake --build build-turbo --target herd-turbo3-codec-test herd-turbo3-attention-test -j4
ctest --test-dir build-turbo -R 'turbo3' --output-on-failure
```

## Status

| Item | Status | Evidence |
|---|---|---|
| Codec unit tests | PASS (2/2) | `herd.turbo3_codec`, `herd.turbo3_attention` |
| Codec format parity | PASS | 8 code words × 8 slots encoded and compared byte-for-byte against `tests/turbo3_reference.hpp`; threshold selection probed on both sides of every boundary (boundary ± 1e-5) |
| Codec round trip | PASS | All-code gather within `2e-5` per element; block norm field equal to the reference |
| Quantization distortion | PASS | Energy-normalized error `< 0.12` over random rows |
| Chunked attention | PASS | `attend_chunk` matches a CPU reference that reproduces the 258-float split-K records (max, sum, 256 rotated sums) with 32-lane reduction; fully masked chunk returns zeros |
| Module off ⇒ zero behaviour change | PARTIAL | With the module off no seam is installed at all, so the binary is the official baseline. With it on, the first 8 output tokens are bit-identical to `none` (`271, 248068, 198, 8160, 579, 264, 7047, 1817`); later tokens diverge because V is approximated by Turbo3. Numbers in `MEASUREMENTS.md`. |
| Numerical agreement with model logits | PASS (measured 2026-11-27) | `herd-sage-logits` + `tests/compare_logits.py`, 9 teacher-forced samples (22-token prompt + 8 decode tokens, vocab 248320) vs `none`: 3-bit with the least-squares row scale gives mean KL 0.00565, max 0.02558, top-1 9/9. Not registered with ctest (needs a GGUF and a free GPU). |
| Net value at 262144 | **NOT WORTH IT (this deployment)** | Nominal V saving 860.0 MiB (344 B/token/layer, 10 layers x 262144) is offset by `score_` +448 MiB (chunk_ 4->32) at load, and the KV pool is allocated lazily, so no KV bytes are freed before experts load. Measured: load VRAM +41.6 MiB only, experts 10179 -> 9798 (-381, 1.067 MiB/slot). Costs: prefill 1.521x at 7221 tokens, 262k full context unusable (1750 s cap reached 59.7%), dual-stream 512 ratio 0.824 and 0.893 in two consecutive runs (0.942 in the alpha_l2 run); none stable at 74.9-75.6 so the decode cost spans -6% to -18%. Worth only if the KV pool must be preallocated at max_context and `none` would OOM (not the case: 980 MiB free after a full 262136 run), or with `score_` back at 64 Mi (net 860 MiB, but prefill 1.97x). |
| Least-squares row scale | PASS | `alpha_ls = norm·<y,c>/||c||^2` written into the row's norm field (`src/turbo3.hip` encode; CPU reference in `tests/turbo3_reference.hpp` updated). Layout, width, codebook and WHT untouched. 512-token greedy: uniq 141, best-period match 0.112, longest run 10 (was 1.000 / 457 with the L2 scale); first divergence from `none` moves from token 23 to 47. ctest 2/2; md5 `e5238b5c`. |
| Long context on real weights | MEASURED to 7221 tokens | `--max-context 262144` loads and runs; a 7221-token prompt gives TTFT 4.82 s (`none`) vs 13.44 s (`turboquant-kv`), decode 92.68 vs 83.40 tok/s, and both emit the same 32 tokens. A full 262144 fill stays open. Table in `MEASUREMENTS.md`. |
| Throughput and 511-interval percentiles | MEASURED | 512 tokens, single stream, interleaved 3 rounds: 74.59 vs 69.62 tok/s, per-round ratios 0.9356 / 0.9313 / 0.9332; dual stream: 76.66 vs 59.86 tok/s combined. Mean/p50/p95 and log paths in `MEASUREMENTS.md`. |
| VRAM footprint | DERIVED ONLY | 744 B/row × 10 layers × 262144 ≈ 1.82 GiB from the row formulas in `README.md`; no measurement |
| Full 262136 acceptance | **none PASS; turboquant TIMEOUT** | `none`: 262,136-token real prompt, GEN 8, `--max-context 262144`, **exit 0**, prefill **1,204,601 ms (217.6 tok/s)**, decode 8 tokens in 663 ms, output `198,262,46369,1102,74451,25,198,262`, **10179/10240** experts, 980 MiB free at end. A prompt equal to `max_context` is rejected (`ERR prompt (262144 tokens) + max_new (8) exceeds the context`), so the usable ceiling is **262136**. `turboquant-kv` (3-bit, `score_` 512 MiB): **exit 124** at the 1750 s cap after **156,467/262,136 tokens (59.7%)**, 90.2 tok/s, 9798/10240 experts, no OOM — the 1.521x ratio at 7221 tokens does not extrapolate (>3x at 100k+). |
| chunk_ budget cost | **PASS (net positive)** | At 262144 with `128<<20` floats: **9798 of 10240** experts resident (none/historic: 10179), VRAM peak 15.03 GiB, 990 MiB free. Dual-stream 512x2: none 75.07 / turboquant-kv 70.75 tok/s = **0.942** (gate >=0.85; historic 0.930), so the 442 lost expert slots cost ~6% and the prefill 1.968x -> 1.521x gain stands. `64<<20` (chunk_=16, ~220 slots) is an untested compromise. |
| chunk_ budget 128 Mi | **PASS (262144 gap closed 1.968x -> 1.521x)** | `seams.cpp:84` `16<<20` -> `128<<20` floats (score_ 512 MiB) keeps `chunk_ = 32` at `--max-context 262144` (was 4). Root cause: `chunk_ = clamp(budget/(n_head*max_context), ...)` shrinks with context, so the same 2000-token prompt gave 650 dispatches at 32768 and 5030 at 262144. 7221-token prefill 1.968x -> **1.521x** (9278 -> 7181 ms; none 4721 ms); 32768 case 1.152x -> 1.124x; 8 tokens bit-identical; ctest 2/2; md5 `0b8b23ab`; criterion <=1.5x misses by 0.02. |
| 3-bit prefill (register-blocked K) | **PASS (32768), NOT MET (262144)** | Score stage now reads the batch's 8 K codes and 8 scales into registers once for all 8 query heads (same `((q*code)*scale)` order, same `__shfl_xor` tree, so bit-identical). 2000-token prefill `--max-context 32768`: tq 3145 -> 1670 ms vs none 1449 ms (2.170x -> 1.152x). 7221-token `--max-context 262144`: 12076-12113 -> 9278 ms vs none 4714 ms (2.495-2.521x -> 1.968x). 8 output tokens identical in both; ctest 2/2; md5 `30e49ed0`. Remaining 262144 gap is the `score_` 64 MiB cache behaviour. |
| V width | **4-bit reverted; current binary is 3-bit** | The 4-bit experiment (below) passed quality but was reverted by user direction to focus on 3-bit prefill cost; `static_assert(sizeof(Block)==50)`, `centroids[8]` in `src/turbo3.hip`, md5 `58cf5f2e…`. |
| Long-sequence quality (4-bit, reverted) | **PASS (4-bit V)** | 4-bit V (66 B/128 dim, 16-level Lloyd-Max, SQNR 20.18 dB) vs `none`: teacher-forced 9 samples mean KL 0.00426, max 0.01234, top-1 **9/9**; 512-token greedy uniq 155, best-period match rate **0.060**, longest run 8 (3-bit: 1.000 / 457). Degeneration eliminated. 7221-token prefill 2.492x (3-bit 2.495x), single-stream decode 0.927 (3-bit 0.930). ctest 2/2 PASS; md5 `cd727c85ce5183702efd8e03efc0d60d`. |
| Long-sequence quality (3-bit, superseded) | FAIL | 512-token: perfect period-55 loop (uniq 47 vs 136, longest run 457 vs 4), first differs from `none` at token 23; teacher-forced mean KL 0.00591, max 0.02644, top-1 8/9. Q8 V was bit-identical to `none` (KL 0, top-1 9/9), so Turbo3 V was the only error source. |
| kv_head-merged split path | PASS, PREFILL ONLY | `resident_fused_split` now decodes each key's V row once per kv head into shared memory (`v_rows[8][256]`, 8 KiB) and reuses it for all 8 query heads. `ctest -R turbo3` 2/2 PASS, including the `max_keys=1026` GQA case that reaches the split path. Real Sage + real prompt of 7221 tokens, `GEN 8`: output ids `32, 417, 39100, 314, 1906, 295, 13205, 1396` are identical for `none` and `turboquant-kv`. Same-run prefill, interleaved 3 rounds: `none` 4791/4804/4813 ms (1507.3/1503.1/1500.2 tok/s) vs `turboquant-kv` 12076/12075/12113 ms (597.9/598.0/596.2 tok/s); ratio 2.514–2.521, output ids identical in every round. The pre-change kernel measured 13.44 s (537 tok/s, ratio 2.79) in an earlier run, so the merge is −10.1% prefill time / +11.3% prefill tok/s. |
| Decode routed off the merged kernel | PASS on dual stream; single stream NOT COMPARABLE | `attend()` uses `resident_fused_split` only for `tokens >= 2` (`attention.hip:448`), so per-token decode takes `resident_scores`/`resident_softmax`/`resident_values` and one layout per call. `ctest -R turbo3` 2/2 PASS, including `run_case(16,2,1,1023,1026)`. Dual-stream 512 combined 70.63 vs 75.97 tok/s (0.930; 0.731 before this gate, 0.781 before the merge). 7221-token prefill TTFT 12.05 vs 4.83 s (2.495x, unchanged). Single stream self-reports 152.9 tok/s with `drafts accepted 408 of 414` (`none`: 65 of 106); those 512 tokens are a perfect period-55 loop (uniq 47 vs 136, longest match run 457 vs 4), so the upstream copy predictor (`main.cpp:567,583`) accepts the guesses and that cell measures output degeneration, not kernel decode. It is not a pass. Full 512-token sequences diverge from `none` at token 23, where `key_launch < 512` and both sides run the same kernel. |
| Per-head V decode on the short-cache and chunk paths | NOT CHANGED | `resident_values` (three-kernel path used below 512 keys or heads/kv_heads > 8) and `attention_chunk_kernel` still decode V once per query head. Their share of runtime is not measured for this revision. |

## Why some rows stay open

1. A full 262144 fill needs a prompt about 36 times longer than the 7221-token
   one measured here, plus the prefill time that goes with it.
2. Logit comparison needs the 13.8 GiB GGUF and a free device; running it in
   CI would make the test suite depend on local weights.
3. KL divergence and top-1 agreement have no independent reference run yet.
4. Per-stream attribution: the `GEN` protocol carries no stream id, so per-stream
   rates are arrival-order approximations; the combined rate and wall time are
   exact. The collectors and their raw JSON are listed in `MEASUREMENTS.md`.

## Test file map

| File | What it proves |
|---|---|
| `tests/turbo3_codec_test.cpp` | Encoding, threshold boundaries, gather, distortion bound. |
| `tests/turbo3_attention_test.cpp` | Chunked attention against the CPU reference, masking. |
| `tests/turbo3_reference.hpp` | CPU oracle for both tests. |
| `tests/compare_logits.py`, `tests/sage_logits.cpp` | Manual logit comparison against the reference run. |

Measurements: `features/turboquant-kv/MEASUREMENTS.md` — drivers
`/tmp/tqbench/{repeat,longctx,dual}.py`, raw JSON
`/tmp/tqbench/{repeat,longctx,dual}.json`, logs `/tmp/tqbench/*.log`.