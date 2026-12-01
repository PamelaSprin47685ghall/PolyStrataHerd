# P0 jykj pilot, 2026-11-29

This section measures **pre-existing** native and current Turbo/YaRN paths, not
the new experimental providers. RX 6800/gfx1030, local authorized test process
using the native stdin/stdout engine only. No HTTP deployment or default
configuration change. Source, exact GGUF, tokenizer and binary identities are
in BASELINE-ASSETS.md.

- Existing CPU kernel/registry suite passed 4/4. The legacy structural checker
  at the pristine source revision also reports 14/18 (see exact failure
  classes in BASELINE-ASSETS.md); do not report it as green.
- Both prebuilt binaries returned all 512 identical greedy token IDs for
  the single-stream fixture with HERD_MODULES=none (anchor-only vs disabled
  overlay). This is not bitwise full-vocabulary logit parity.
- Existing native vs current launch module list ran once each with a 32,768
  context **limit**, 41 prompt tokens, batch 2, greedy native line protocol,
  512 output tokens, and all 511 observed intervals. Both reported 10,240
  loaded expert slots. Current profile here means Turbo4 K/Turbo3 V, YaRN 2.0,
  stable-checkpoint and resident-trim.
- Both module selections also completed two true BGEN slots, each returning
  512 outputs/511 intervals, on two different tokenizer-encoded prompts in
  the same 32,768 configured limit. BT/BDONE were checked per slot. This is
  not a 32K prompt, and it is not a 262K/524K capacity measurement.
- The older driver left stdin open after QUIT; some baseline runs required
  cleanup on the test process and its single-stream "client wall" included
  teardown. Do not use that metric. It is separate from the complete
  generation records and engine DONE times. The driver now closes input,
  records exit, excludes cleanup from request timing, and fails incomplete
  DONE/BDONE observations. A subsequent real 14-token prompt + 32-output
  GEN on the native path exited normally (QUIT, code 0); client wall
  was 0.76 s, not inflated by teardown. A whole-model hash also overlapped part of the
  diagnostic work. This is one non-randomized pilot, not throughput signoff.

The standalone research CTest passed 10/10 on jykj (8 CPU tests and 2
actual gfx1030 device tests, SAW and LeapQuant), including two cross-provider
CPU witnesses. Three benchmark-driver regression tests and four passive
baseline-tool tests passed. The original NumPy oracle passed 10/10 on CPU.
These tests do not certify live cache ABI, deployed quality or full capacity.

| Pilot observation | Native/off | Current profile |
| --- | ---: | ---: |
| Single GEN engine decode, tok/s | 82.99 | 82.60 |
| Dual BGEN wall combined, tok/s | 86.81 | 121.73 |
| Dual BGEN steady aggregate, tok/s | 89.63 | 127.52 |

Before claiming any live new-provider result, keep the zero-feature comparison
and this current-profile comparison separate. Use the actual new owner in a
private build with a complete fail-closed profile, then test native look-ahead,
slot bind/copy, same-format archive round-trip, full logits, true concurrency,
and long prompt + configured output. Never infer long-context capacity or
model quality from the new CPU/HIP math checks or this 41-token run.
