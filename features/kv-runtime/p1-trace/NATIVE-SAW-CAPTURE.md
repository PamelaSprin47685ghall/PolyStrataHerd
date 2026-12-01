# Current-cap native SAW shadow capture slice

`native_saw_capture_qwen35.cpp` is uninstalled pinned-source glue. No hook,
binary selector, CMake target, serving path, or position limit is changed.
Its input is the existing device `Qwen35::k_` (post-RoPE FP32) and `v_`
(projected FP32) after the original `attn_store` for the verified block,
before that stream can reuse scratch. The dispatcher must already prove that
placement and exact call order; the view code intentionally never calls or
replaces the original. It requires the current 128 context cap, pinned
geometry, exact absolute row span and Q8 native format, and rejects
recording, graphs, drafts, batch/ring, alternate attention, multi-engine
split and image modes.

The checked private encoder gathers each token-major K head into reusable
device stage space and calls the existing G64 packer. It uses the pinned
Q8 writer only on the separate, pre-offset shadow arena, with the native
interleaved V plane layout. Device ranges, active device, disjointness and
uncaptured stream are checked. Pack statuses and output Q8 code/scale
validity are verified synchronously before publishing a successful layer;
launch and completion are not equivalent. Inputs are never written, Q/output
are not replaced and native cache authority stays unchanged. Unknown HIP
completion forbids releasing the backing until safely retired; this
private harness reports poison rather than attempts device rollback.

With single-owner serialization, the CPU transaction admits an engine,
stream, device, sequence, lease, exact span and ascending ten layers.
Ordinary visibility remains committed-only. Even a prepared view requires
all ten successful layer receipts. A later fingerprint check is not a
stand-in for capture ordering: exact shape and completed GPU operations
are both required. Commit requires the exact native accepted endpoint
and verified stream completion once native eval returns. If endpoint
collection fails with unproved retirement, the caller must call
`cancel(false)` and retain the affected backing; a successful early layer
does not authorize partial publication. Benign discard or terminal poison
does not undo native writes.

The focused CPU test mocks encoding/fence receipts, checks invalid views,
aliases, mismatched owner/span, early/partial publication, poison and the
actual tiled prepared/committed visibility contract. The pinned bridge is
only a compiled translation unit; no live binding, model run, device test,
capacity, acceptance or performance result is established.
