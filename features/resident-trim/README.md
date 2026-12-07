# resident-trim

On a static, low-residency (`< 75%` of total experts GPU-cached), single-device, unpooled engine with no expert swapping or pinned mirror and at least 8 GiB of host and cgroup headroom, the module additionally advises away complete system pages contained in GPU-resident expert weights. Pages touched by any CPU-resident expert span are excluded. Under dynamic residency (`n_swap_ > 0`, mirror, or split) or high GPU residency (`>= 75%`, including dynamic KV eviction from full residency such as `10462/10496`), an unpooled engine with sufficient headroom keeps GPU-resident experts' host pages (`keep`) instead of triggering `MADV_DONTNEED` KFD page-table invalidation stalls. Set `HERD_RESIDENT_TRIM_TRACE=1` to report decisions and advised bytes. Other configurations retain upstream behavior described below.

Upstream `Engine::trim()` advises `MADV_DONTNEED` on the expert slices that just
answered (half of the resident experts, 2-3 spans each).  On this card the page-table
invalidation that follows makes the *next* answer's first prefill wait 1.5-1.9 s when a
request arrives within ~1.8 s of the previous one; the same prompt costs 141 ms when
requests are 3 s apart.  Measured with an LD_PRELOAD HIP trace: the wait is one
`hipStreamSynchronize` in the prefill, and the interval-0.2 s burst went 1810-1886 ms
before the module and 156-159 ms after.

Two seams on `src/poly/engine.cpp`, nothing else: `Engine::trim` sets a
thread-local scope whose keep flag is decided once per call from the engine it runs on,
and `drop_pages` skips a drop only when all five hold -

- it was called from inside that scope on this thread (every other `drop_pages`
  caller keeps upstream behaviour: relock, cover, load, follow, rekeep, `drop_images`),
- `Engine::all_cached()` is true, so every expert of the engine is in its cache,
- `Engine::pool_on_` is false: a pooled engine's trim hands back the pages of the
  experts it did not keep, and the RAM budget needs them,
- `MemAvailable` is at least 8 GiB, and a cgroup v2 memory limit, where one applies,
  has the same room left (below either floor the drop is what keeps the machine
  alive, so the module steps aside; a limit that cannot be read is never treated as
  room),
- the span is at least 64 KiB (a whole expert slice, not an incidental small range).

Each nesting level decides for its own engine and restores the level outside it, so
`next_->trim()` on a split run is judged by its own residency, not this engine's.

Everything else in `trim()` still runs: `hfree(h_res_)`, the doorbell DtoH, the LRU
bookkeeping, `pool_fill()`, `lock_idle_` and `next_->trim()`.

Not selected: `register_seams` is never called, no seam is installed, behaviour is
upstream's.  `HERD_MODULES=none` prints `no seams in this image`.

Cost when all experts are resident: their host pages are no longer returned, so RSS keeps up to the
expert set (~11.7 GiB of mappings, shared with the page cache).  This is the trade the
module makes, and why the 8 GiB floor is a condition rather than a comment.

## Measured on this machine

| cadence | before | after |
|---|---|---|
| 3.0 s between requests | 158 ms | 158 ms |
| 0.2 s between requests | 1810-1886 ms | 156-159 ms |
| 512-token single stream | 73 tok/s | 73 tok/s (`512 generated in 7009 ms`) |
| 3-turn conversation | - | 137/140/127 ms to first token |
| two concurrent 128-token | - | 117 / 222 ms to first token |
