# turboquant-kv — Turbo3 V cache + Q8_0 K cache

L2 feature module. It keeps the attention caches of Qwen3.6-family models
(`qwen35moe`) in a smaller form: the keys stay Q8_0, the values become Turbo3.
The module is off by default and is only armed when every condition below holds;
it never half-arms.

## Build and mount

```sh
cmake -S . -B build -G Ninja -DHERD_FEATURE_TURBOQUANT_KV=ON ...
cmake --build build --target strata-poly -j4
HERD_MODULES=turboquant-kv ./build/upstream/strata-poly --help
```

`herd_declare_feature(turboquant-kv, OPTION HERD_FEATURE_TURBOQUANT_KV, DEFAULT OFF,
OBJECTS src/seams.cpp src/turbo3.hip src/attention.hip,
LINK_PRIVATE strata_hip_runtime,
HOOK_UPSTREAM_TUS src/poly/qwen35.cpp src/poly/engine.cpp)`

The module is an `OBJECT` library: it takes effect through linker sections only.

## Armed conditions (fail-closed)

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

## Row layout

`width = n_kv * head_dim = 2 * 256 = 512`.

| part | bytes per row | layout |
|---|---:|---|
| K | 544 | `width` int8 codes + `width/32` FP16 scales (Q8_0) |
| V | 200 | `width/128 * 50` (Turbo3) |
| K+V | 744 | |

Full-attention layers = 10. At a 262144-token context the caches take
`744 * 10 * 262144 = 1.82 GiB`, against `1088 * 10 * 262144 = 2.66 GiB` for a
Q8_0 K and V pair. Both numbers are arithmetic from the row layout, not
measurements.

## Seams

`origins[11]`, all resolved against upstream mangled symbols:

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

`kv_ring()` keeps a device ring plus a host copy (`h_k_codes` / `h_v_codes`,
`max_context` rows each); `streamed_attn` copies a cold segment through
`q4_stage` and then runs `attend_chunk`.

## Diagnostics (test-only builds)

Available only when the module is built with `HERD_TURBOQUANT_TEST_DIAGNOSTICS=1`:

- `HERD_TURBOQUANT_DIAG_V=1` — prints `layer/pos/relative_l2/cosine`; requires graphs off.
- `HERD_TURBOQUANT_DIAG_Q8=1` — makes V use Q8_0 (544 B/row) as a precision control.

Neither is a product switch.

## How to measure

There is no benchmark script in `tools/`. Drive the engine directly and timestamp
every output line:

1. Encode a real prompt with the offline tokenizer, not arbitrary ids. Arbitrary
   ids send the model into a degenerate loop, the routed experts collapse onto a
   few cached ones, and decode looks 2.5x faster than it is (measured: 179 vs 70.5
   tok/s on the same binary and flags).
   ```sh
   PYTHONPATH=third_party/upstream/terminal/tools python3 -c "import sys; sys.path.insert(0,'third_party/upstream/terminal/tools'); from strata_tokenizer import Tokenizer; t=Tokenizer.from_dir('runtime/sage-a1p5/tokenizer'); print(','.join(map(str,t.encode('Explain why a B-tree keeps its height logarithmic, and how a split propagates to the root.'))))"
   ```
2. Start the engine under the pinned ROCm environment and write `GEN 512 <ids>` to
   stdin; record `time.monotonic()` for every `T <id>` line.
   ```sh
   sudo -n -u kunweiz env ROCM_PATH=/opt/rocm/core-10.2 \
     LD_LIBRARY_PATH=/opt/rocm/core-10.2/lib HIP_VISIBLE_DEVICES=0 \
     HERD_MODULES=turboquant-kv ./build-turbo/upstream/strata-poly --serve \
     --model /home/kunweiz/models/SAGE-A1P5-DERISKED-TRUE-RCO-13.8GiB.gguf \
     --max-context 262144 --batch 2 --kv q8_0 --vram-reserve-mib 1024
   ```
3. Report the mean, p50 and p95 of all 511 intervals, decode tok/s from
   `(tokens-1) / (t_last - t_first)` (line buffering makes per-line deltas
   bimodal: a burst arrives in one read), and the peak of
   `/sys/class/drm/card1/device/mem_info_vram_used`.

Results live in `MEASUREMENTS.md`.
