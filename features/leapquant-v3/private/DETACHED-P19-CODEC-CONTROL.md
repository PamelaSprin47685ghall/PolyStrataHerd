# Fixed p19 codec diagnostic

Use the verified real layer-0 exposed p19 pair from the retained stock GDN
split. This separate experiment preserves `B.past` exactly and only applies
the existing reference `Boundary::encode` with the fixed rank-2 and
row-smoothing settings to each of the 32 matrices in `B.s`. A matrix is
transposed from native [value column][key row] to the reference row-major
orientation before encoding, and transposed back after materialization.
Casting the reconstructed values to finite binary32 is intentional: those
are the actual bytes a later detached transplant would read.

`detached_codec_matrix_main.cpp` requires a regular, stable, exact
524,288-cell input independently pinned to the p19 source. Its output is
only the reconstructed dense B.s plane. The run wrapper separately retains
the immutable exact B.past, verifies both original pins, pins the output,
and independently recomputes all head errors from the two dense planes.
No disk codec, codec size/result compression ratio, GPU, module routing or
performance is measured by this tool. Head failures abort the entire
artifact; no parameter retuning or silent substitution is part of the run.

A future detached stock test should keep the existing exact transplant
image and artifacts untouched. A separately pinned image must import
the same exact B.past and the verified decoded B.s into disjoint fresh
p19 buffers, check both imported start planes byte for byte, and run the
same gates and 38 continuation rows. Compare both p57 planes and every
post-RMS/SiLU pre-W_o readout to the existing exact detached control.
The stock GDN RMS grouping and epsilon are fixed; the analytic bound
through RMS requires independent pre-RMS inputs/denominators. Without them,
report directly observed output deltas, not inferred amplification.
Nothing in this plan grants permission to overwrite live engine state,
deploy an optimization, or call any precision result an acceptance pass.
