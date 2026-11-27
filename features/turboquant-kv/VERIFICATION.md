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
| Numerical agreement with model logits | NOT MEASURED | `herd-sage-logits` is an explicit target that needs a GGUF and a free GPU; it is deliberately not registered with ctest |
| Long context on real weights | MEASURED to 7221 tokens | `--max-context 262144` loads and runs; a 7221-token prompt gives TTFT 4.82 s (`none`) vs 13.44 s (`turboquant-kv`), decode 92.68 vs 83.40 tok/s, and both emit the same 32 tokens. A full 262144 fill stays open. Table in `MEASUREMENTS.md`. |
| Throughput and 511-interval percentiles | MEASURED | 512 tokens, single stream, interleaved 3 rounds: 74.59 vs 69.62 tok/s, per-round ratios 0.9356 / 0.9313 / 0.9332; dual stream: 76.66 vs 59.86 tok/s combined. Mean/p50/p95 and log paths in `MEASUREMENTS.md`. |
| VRAM footprint | DERIVED ONLY | 744 B/row × 10 layers × 262144 ≈ 1.82 GiB from the row formulas in `README.md`; no measurement |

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