# Native detached p19 codec continuation, private witness

Separate candidate only. Use the readonly compiled image or rebuild from a
fresh private directory. The guarded generator pins the exact previous
full-precision source, preserves every line up to its original `main`,
and replaces only the process admission/receipt. The earlier source,
executable and exact control are never edited. Compile and link as in
`NATIVE-TRANSPLANT-WITNESS.md`, substituting generated file
`native_frozen_gdn_codec.cpp` and new executable `leap-stock-gdn-codec`.
Pin the same stock kernel object and the manifest of this separate image.

The codec input must come from the separately verified fixed rank-2,
row-smoothed CPU reconstruction. Pin that complete artifact independently
before passing its SHA-256; the native process verifies those bytes, exact
shape and finite f32 but cannot establish its computation from a caller hash.
Do not use the CPU synthetic preflight fixture as codec evidence. The exact
p19 original pair, frozen inputs, full retained replay and completed exact
detached control are independently pinned constants. The native candidate
cross-checks the exact detached control p19 and p57/readout against the
retained original, creates a composite of causal unchanged B.past and the
decoded B.s, and checks both actual device readbacks exactly before enqueueing
the 38-row continuation. Original disjoint allocation, poison, three events,
recovery and finite terminal/readout checks remain unchanged.

CPU-host admission (does not invoke HIP):

```sh
"$X/leap-stock-gdn-codec" --preflight-codec 358637bd \
  "$SPLIT/frozen.bin" "$SPLIT/actual.bin" "$EXACT/actual.bin" "$DECODED" "$DECODED_SHA"
```

Only after separate executable/input pin, GPU identity, idle guard, admission
lock and authorization, replace `--preflight-codec` by
`--standalone-stock-gdn-codec` and append a new nonexistent output path.
Retain actual stdout/stderr/process exit and compute a trusted parent-side SHA
of the new observation. Read all 38 output rows and both terminal planes:

```sh
python3 -B features/leapquant-v3/private/check_detached_codec_native.py \
  --stdout "$STDOUT" --stderr "$STDERR" --exit-file "$EXIT_FILE" \
  --control "$EXACT/actual.bin" --actual "$OUTPUT" --decoded "$DECODED" \
  --actual-pin "$OUTPUT_SHA" --decoded-pin "$DECODED_SHA"
```

The output ABI is the same five arrays as the standalone FP32 witness,
but the receipt is distinct: `LEAP_STOCK_GDN_CODEC_DONE`, with the
decoded matrix pin and exact-import scope. Offline comparison requires the
exact pinned prior full-precision baseline, exact p19 observed copies, and
causally unchanged p57 B.past; differences in p57 B.s and every continuation
readout channel are reported as observed differences, not thresholds. This
does not certify quantized storage, live restore, broader Sage behavior,
performance, or the safety of routing model output through a new mechanism.
