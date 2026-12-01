# Private G64 tile decode plus host merge witness

This is an opt-in source slice, not installed, linked to an engine, or
executed on a device. The ledger-authorized committed or prepared CPU
`TiledRead` is the only supported caller of `HipTileLoader`; its named
loader interface itself is not a read capability. It checks a tile against
the canonical four slices in the validated arena. Then on the same
explicit, uncaptured stream it invokes the pinned G64-to-native-FP16 decoder,
converts half K and interleaved Q8 V, fences the stream, and synchronously copies only decoded tile payloads
to host scratch. The same CPU streaming merge checks each value before
publishing the final result. Invalid per-row G64 or per-lane V is carried
as NaN into the merge, never treated as a substituted numerical value.
No fallback.

Caller responsibilities: same device, two live/disjoint GPU allocations
consistent with the plan, no writes across the committed frontier, serialized
stream and ledger use, and a stable unaliased host workspace. The loader
drains the stream on any attempted dispatch and makes dispatch/fence/copy
HIP errors sticky;
on a failure with unknown completion, retain affected memory until externally
retired. Do not use with native VMM backing not recognized by
`hipMemGetAddressRange`, HIP graphs, or concurrently published state.

Device tile workspace is `2564 * tile_rows` bytes independently of prefix
length (512 bytes half K, 4 row status bytes, 1024 bytes FP32 K, 1024
bytes FP32 V). The CPU merge still needs its own tile scratch. Traffic
and launches scale with visible rows; per-tile synchronization makes
this an intentionally simple proof-of-path, not a performance design or
an all-device attention merge. Existing native G64 and Q8 routes, context
caps and production selectors remain unchanged.

Next admission requires a standalone device witness with known packed
rows, exact checked descriptor ranges, invalid G64/Q8 rows, reset/rejected
suffix negative cases, and no device or host publication on failed read.

## Optional nonzero K/order witness

`long_g64_hip_key_order_witness.hip` is a separate binary. It uses real
packed rows on both physical GQA heads (query heads 0, 7, 8 and 15). At
physical head 0, H16 inverse acts on constant signed coefficients, yielding
only native channel 0. At head 1 the input uses alternating signs, yielding
only native channel 1. With Q[0]=Q[1]=4 and K amplitudes below, the unshifted
scores after dividing by 16 are:

| physical head | committed scores | prepared self score |
|---|---|---|
| 0 | 1, -1 | 2 |
| 1 | -1, 2 | 1 |

Each V row uses distinct codes and channel-group FP16 powers of two. Compare
all output channels to independent scalar softmax and value formulas before
preparation, after authorized self inclusion across the 2+1 tile boundary,
and after commit. Over the second tile, a deliberate V codes/scales offset to
another real row stays inside the allocated arena but is rejected by the
loader before that tile's launch, with the earlier output unchanged. The CPU
fixture independently computes the Walsh sums and shows that valid, finite
V rows swapped by a faulty loader still give an incorrect result: shape,
finiteness and normalization alone cannot catch mispaired K/V.

`long_g64_key_order_cpu_test.cpp` requires only C++17, the fixture header,
and the private KV headers. The optional HIP test binds exactly the existing
tile and fine-codec objects; it does not replace the original witness or
imply native engine, context capacity or all-device performance evidence.
