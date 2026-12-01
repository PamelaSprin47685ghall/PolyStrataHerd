# Bounded tiled attention read: isolated CPU reference

`herd_kv/long_g64_tiled_read.hpp` implements one Sage post-RoPE query
head over committed G64-K/Q8-V rows. It obtains the four checked
`long_g64::Layout` slices for each tile and delegates *decoded* native
K/V loading to a synchronous caller. The reader does not allocate or
decode the arena or assume that a strided span is one contiguous copy.
The pinned 16-to-2 GQA map is `query_head / 8`; dot scores are scaled by
`1/16`. For absolute query position `p < committed`, the loader sees
exactly `[0,p+1)`, in order, without even requesting future rows in any
partially filled tail tile. A ledger epoch mismatch, poison, loader
error, or incomplete/nonfinite data leaves the output unchanged.
The caller must serialize its ledger and payload mutations.

For a nonempty tile, let `m` be its maximum score, `s` the sum of
`exp(score-m)` and `w` the sum of `exp(score-m)*V` vectors.
For two disjoint consecutive tile summaries, take
`M=max(m1,m2)` and rescale each sum by `exp(mi-M)` before adding.
Expansion recovers the exact merged sum in real arithmetic; induction
proves it for every prefix, and the final attention is `w/s`.
The FP64 reference avoids exponential overflow by never exponentiating
a positive shift. It does not assert equality to native HIP softmax,
projection/gating or full-model logits. The only output narrowing is
FP32 after normalization, with defensive clipping at the global finite
FP32 bounds (a real convex combination cannot exceed them).

A caller supplies `2 * 256 * tile_rows` FP32 decoded workspace elements.
Two fixed 256-channel summaries (max, mass, weighted FP64 vector) plus
one FP32 output candidate are included in `scratch_payload_bytes()`.
The budget excludes caller tensors, loader workspace, stack metadata and
allocator overhead. The hard limit of 1,024 rows bounds decoded CPU
scratch at 2 MiB for a single head, independently of admitted context.
This sequential CPU reference does not predict batched HIP memory or
latency.

The next device component should decode checked K and V plane tiles on
the owner stream and validate status before local softmax merge. A live
prefill still needs a **separate transaction-local authorized prepared
view** for same-call self-attention, distinct from ordinary committed
reads. This reference deliberately rejects even validated but uncommitted
rows. Do not raise the existing short owner cap, reuse full-prefix
native HIP attention as a tile primitive, or publish a pending row to
make self-attention work. GPU, integration and capacity remain unverified.

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pedantic -fsanitize=undefined \
  -Ifeatures/kv-runtime/include features/kv-runtime/tests/long_g64_tiled_read_test.cpp \
  -o /tmp/long-g64-tiled-read
/tmp/long-g64-tiled-read
```

A deterministic prepared-prefix fixture for the next adapter: set tile size
to two and every score to zero. Let two committed values be `[1,3]` and
three prepared values be `[9,17,101]`. Before acceptance, an ordinary read
must return 2. Transaction-local queries at positions 2 and 3 must return
13/3 and 7.5, respectively, including self but not a future row. Accept only
the first two prepared values and the ordinary read must now return 7.5;
a leaked rejected value would produce 26.2. This is an admission/visibility
counterexample, not permissible quantization drift.
