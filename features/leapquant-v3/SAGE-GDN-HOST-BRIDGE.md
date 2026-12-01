# Private Sage GDN host boundary

The offline `leapquant/sage_gdn_bridge.hpp` connects the pinned Qwen35 GDN
tensor layout to one LeapQuant `Window`. It makes no engine call and borrows
only fenced, host-visible values passed by a future caller.

1. After establishing sequence generation and position, capture a layer's
   entire native `B.s` matrix buffer (not its adjacent convolution state).
   The bridge selects one value head and transposes its native
   `[(head*d + value)*d + key]` cells to the reference's row-major
   key-by-value form. A capture for a newer generation resets the bridge;
   a capture during speculative work or with the old generation fails.
2. Begin a bounded transaction (at most 128 pending rows). Return the
   attempt lease to the caller. Supply each normalized/gated token row
   using the existing `[Q heads][K heads][V heads]` layout and per-value-head
   decay/share arrays. `head % k_heads` picks Q and K; V and gates are
   indexed by value head. Input Q already includes native scale; GDN
   convolution and transforms are not repeated by the bridge.
3. Each advance returns the tentative pre-output-normalization readout,
   preserving ordinary reads of the committed prefix. Only a matching
   generation and lease can accept a prefix or discard all; neither a
   stale callback nor a rejected suffix can publish a new boundary.

Static source basis: pinned upstream `qwen35.cpp` around 88–100 and
710–769, and `kernels.cu` around 3075–3129. This checks those shape/layout
invariants (and a private 256-head bound) but is not evidence of tensors
captured from a running Sage process. Next bind the native norm/gate and
state seams on the same stream, capture one real layer/head and compare
its native pre-output readout with the offline bridge. Production adoption
would separately need device encoding, convolution and matrix publication
together, all-layer transactions, batch, speculative and reset paths and
the distinct block-read operation. This bridge cannot claim those, native
FP32 parity or memory savings.

Run the isolated host test:

```sh
g++ -std=c++17 -O1 -Wall -Wextra -Werror -pedantic -fsanitize=undefined \
  -Ifeatures/leapquant-v3/include features/leapquant-v3/tests/sage_gdn_bridge_test.cpp \
  features/leapquant-v3/src/window.cpp -o /tmp/herd-sage-gdn-host && /tmp/herd-sage-gdn-host
```

## Coupled convolution and matrix checkpoint

`leapquant/sage_native_pair.hpp` implements the next host-only step for one
GDN layer. In pinned `Qwen35::alloc_caches` and `save_layer`, the physical
segment is `[B.past][B.s]`: the three historical convolution rows have
`3 * (2 * key_heads + value_heads) * dim` floats and the matrix has
`value_heads * dim * dim` floats. The new bridge keeps their original
native order and exposes only one immutable checkpoint at a time through
a generation-bound handle. Restore validates whole length and accepted
position before writing the packed destination. It never separately
publishes the convolution or matrix.

An open lease bounds the trial window. The caller supplies one native
paired image at the independently authorized accepted endpoint, after
the proper stream fence. A mismatching keep cannot publish it; zero
keep discards the candidate, and reset requires a newer generation,
no active lease and a complete valid replacement. No trial state is
visible from an ordinary read. Host calls and raw destination access
are serialized by the caller; old immutable snapshots can outlive
publication. This code does not infer GPU ordering, perform device
copies, or prove all-layer publication or speculative generation.
For device wiring, copy the whole contiguous native layer span on the
original stream and publish the new host checkpoint only once both the
engine authorization and completion are verified. The read-only GDN
block path does not produce a native accepted-state capture on its own.
