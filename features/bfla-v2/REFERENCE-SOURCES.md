# BFLA v2 source and reference boundaries

- [Paper v2 (2026-10-26)](https://arxiv.org/html/2605.12193v2), §3.2–3.3 and Appendix A: post-RoPE inputs; headwise RMS then global head averaging; adjacent channel reduction; second RMS and orthonormal Walsh–Hadamard; pooled block mean; per-block-scale FP8 reconstruction; ReLU dot with inverse-square-root scaling; log-sum-exp over packed query/head rows. The paper's Ratio-K clamps in **tokens**, then rounds to blocks. Mandatory sink, aligned local band, and query-range blocks jointly consume that quota. The protected prompt suffix is defined in reference packed tiles, separate from the selection tile and chunk boundaries.
- [Author operator source, 73f5ca8e](https://github.com/Alicewithrabbit/BFLA/tree/73f5ca8e938989b2241c45b59044777dc7308756): generalized feature/pooling in [features.py](https://github.com/Alicewithrabbit/BFLA/blob/73f5ca8e938989b2241c45b59044777dc7308756/operator/bfla/_kernels/features.py) confirms the steps, `1e-6` RMS epsilon and per-block `max(abs(mean), 1e-6) / 448` E4M3 scale. The [default selector](https://github.com/Alicewithrabbit/BFLA/blob/73f5ca8e938989b2241c45b59044777dc7308756/operator/bfla/_kernels/selection.py) casts dots to BF16 inputs, preserves a particular GPU reduction order near ties, and has candidate/mandatory masks. The released [supported matrix](https://github.com/Alicewithrabbit/BFLA/blob/73f5ca8e938989b2241c45b59044777dc7308756/README.md#supported-configurations) does not cover Sage's D256/GQA ratio 8 or gfx1030. The paper and later source are pinned separately; no assertion that this November source is the exact October benchmark code.

`index_reference.hpp` is an independent CPU equation reference, not a vendor
code copy, runtime indexer, actual GPU bit-parity proof, or performance result.
It uses double (and long-double feature accumulation) and finite E4M3
nearest-even code conversion; the released paths can round feature storage or
dot operands to BF16 before scoring. It intentionally accepts no production
defaults and rejects an infeasible mandatory-block quota. The simpler B0
control remains separate: it accepts holey cache snapshots, raises the quota
when mandatory support would otherwise be discarded, and uses an explicit
block-unit approximation and conservative whole-tile protection.

Portable strict check, from the repository root:

```sh
c++ -std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror -pedantic \
  -Ifeatures/bfla-v2/include features/bfla-v2/tests/index_reference_test.cpp \
  -o /tmp/herd-bfla-index-reference-test
/tmp/herd-bfla-index-reference-test
```

Before a runtime claim: fixture the official operator's pre-pool features,
partial-block scale/codes, near-tie scores and selected IDs on a supported
SM90 geometry; record source SHA, dtypes and per-stage error. Then separately
test the actual Sage post-RoPE rows and GQA-8 layout; no native reference
operator can directly certify that configuration. Verify true HIP prefill
dispatch, incremental chunk/restore index parity, absolute causal masks,
protected tail and no hidden history loss before measuring quality or TTFT.
