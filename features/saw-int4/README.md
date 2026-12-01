# SAW-INT4 research provider

Herd-SAW-S4/v1 is an independent reference and GPU witness, not an upstream
engine replacement and not a binary-compatible implementation of the paper.
It is not selected by the server, and currently installs no seam. The
CPU library declares little-endian scale bytes, low-nibble-first signed S4,
ties to even using the stored scale, and reserves code -8. K/Q rotate only
after the caller's RoPE. V can remain in its original domain or rotate,
and split attention inverts the V transform only after merge.

`herd_saw_reference` supports reference H16/H32/H64, scale groups 32/64/256,
and explicit binary16/binary32 scales. The optional `herd_saw_hip` witness
supports FP32 input, H16, and one binary16 scale per 256-channel physical
head. The SoA payload is 130 bytes/head, 520 bytes/token/layer for two K/V
heads, versus 464 bytes for Turbo4K3V. This is algebraic payload, not measured
peak VRAM. The GPU witness does not own a slot, archive, graph, allocator,
or KV lifecycle; its visible prefix is an explicit caller argument, and
its one-workgroup-per-query reduction is a correctness baseline, not a
long-context optimization. It does no runtime device selection.

Standalone CPU verification:

```sh
cmake -S features/saw-int4 -B /tmp/herd-saw-cpu
cmake --build /tmp/herd-saw-cpu -j4
ctest --test-dir /tmp/herd-saw-cpu --output-on-failure
```

Add `-DHERD_SAW_ENABLE_HIP=ON` and specify the intended HIP compiler,
`CMAKE_HIP_ARCHITECTURES=gfx1030`, and ROCm install when building the HIP
witness. Run it only on a permitted device. Its stream must complete and
all synchronous launch errors plus asynchronous status records must be
checked before the caller exposes results. Valid rows may be partial on
failure, so a caller must not publish the batch. The reference comparison
covers exact representable inputs; arbitrary GPU floating-point WHT can
differ by FP32 rounding from the CPU FP64 reference near quantization ties.

Production remains blocked on the sole-owner KV adapter and numeric/real
service gates: recorded positions, GQA batch/sequence isolation, snapshots,
prefill kernels, native Q8 passthrough, and paired model quality/throughput/
peak VRAM measurements. Do not treat standalone tests as that acceptance.
