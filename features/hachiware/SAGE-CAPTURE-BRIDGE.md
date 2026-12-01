# Private Sage capture bridge (no engine dispatch)

The header `hachiware/sage_capture_bridge.hpp` is an executable host
boundary between a future pinned Sage capture and HachiWare's immutable
active bank. It uses the real `herd::kv::SequenceLedger` and
`hachiware::ActiveBanks`, never an engine pointer as identity.

- Initial profile: 40 layers, 10 full-attention layers (3,7,…,39), 16
  query heads, two physical KV heads, head width 256, single text slot,
  no ring, recording, graph, or speculation. One anchor layer is
  predeclared. Rank selection and casts are not part of this bridge.
- Reserve before entering an engine transaction. Submit each full-attention
  layer exactly once with the lease's absolute position range, normalized
  **pre-RoPE** K, original V, actual **post-RoPE** K, and actual post-RoPE
  Q only for the declared anchor. The caller must provide completed host
  copies before scratch reuse. Reject wrong range, incomplete copies,
  nonfinite values, missing/duplicate layers and incorrect extents.
- Commit only after native eval success and an observed engine position
  exactly at the accepted endpoint. Keep only the accepted prefix; read
  APIs copy committed rows and choose the last committed anchor Q, not
  the last row of an attempted span. Failure can discard the uncommitted
  range, or poison the bridge when engine mutation is unknown. A new
  sequence/layout must construct a new bridge; reset and copy are not
  supported by the bridge and no live interlocks are claimed.
- Initial bank and subsequent publication are bound to this instance's
  committed generation/revision/frontier and canonical physical-head
  geometry. A reader can continue using its old snapshot while a new
  transaction is in flight. This uses the existing **one commit step**
  bank contract, not a proof of multi-commit refresh intervals.
- The checked host spool is a fixed-length diagnostic, not a compressed
  cache. The FP32 payload is 77,824 bytes per token (9.5 MiB at 128 rows)
  before allocator overhead and bank copies. This is not a staging design
  or capacity claim at longer contexts.

## Follow-on capture seam

In pinned `Qwen35::attn` (`qwen35.cpp:1225`), ordinary resident dispatch
computes Q and then calls `attn_store` (`qwen35.cpp:824`), which projects
K/V using `lin_pair` and rotates K. Inside that ordinary path, copy
`v_` after projection, normalize `kraw_` with a same-stream norm-only
equivalent of `head_norm_rope_kernel`'s RMS and `w[i]` operation, and
copy the actual subsequent `k_` without applying RoPE again. Copy
the anchor layer's actual `q_` before reuse. Keep explicit absolute
position and RoPE configuration receipts. The existing normalized code
does not expose pre-RoPE K: neither raw `kraw_` nor rotating back `k_`
is a verified substitute. Only accept a capture after a fence on the
actual original stream. Outer native `Engine::eval` success plus
observed position governs the commit. Keep `read`, graph, batch,
cache archives and speculative `window/keep` excluded until their
separate lifecycle handling is implemented.

None of those hooks, normalization kernels, native fences, GPU capture,
factorization, routing, or memory release are wired by this host bridge.
No provider is registered and no production path runs it.

## CPU regression

From repository root:

```sh
g++ -std=c++17 -Wall -Wextra -Werror -pedantic -O1 \
  -fsanitize=undefined -fno-sanitize-recover=all \
  -Ifeatures/hachiware/include -Ifeatures/kv-runtime/include \
  features/hachiware/src/reference.cpp \
  features/hachiware/tests/sage_capture_bridge_test.cpp -pthread \
  -o /tmp/herd-hachi-sage-bridge-test
/tmp/herd-hachi-sage-bridge-test
```
