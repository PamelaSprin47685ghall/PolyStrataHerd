# Block-sparse attention reference (B0, CPU only)

This is the explicit block-sparse control from §6 of the attached design, not a
port of BFLA V2's published compact index or its HIP runtime. It installs no
seams and is not a production module or launcher option.

The planner returns an ephemeral, sorted block support at one epoch. Ratio-K
uses absolute visible block bounds, never an offset within the current chunk.
Sink, recent, tile-local, and partial blocks override the nominal budget; a
known protected tail, unknown end with tail protection, or non-prefill mode is
dense. The attention oracle additionally applies per-token absolute causality;
omitting a token from one query never changes stored history. Retained mass
compares the same Q, K, and V representation with and without the support
restriction. Scores must come from a caller-supplied, matching-domain index;
the included signed mean projection is only a deterministic control.

```sh
cmake -S features/bfla-v2 -B /tmp/herd-bfla -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/herd-bfla --parallel
ctest --test-dir /tmp/herd-bfla --output-on-failure
```

Not implemented: actual prefill routing, incremental/transactional device
index, HIP split/merge or GPU top-k, source-paper feature fidelity, and
Sage/GFX1030 quality and performance qualification. Do not change the service
default based on this CPU control.
