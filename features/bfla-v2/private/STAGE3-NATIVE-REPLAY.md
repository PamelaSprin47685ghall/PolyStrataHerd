# Stage 3 private native pre-gate replay candidate, not installed

`stage3_native_replay_main.cpp` is a narrow standalone driver on the
existing exposed `sage-p1-staged.json` only. It does not replace native
attention, use Stage 2 support, mix private hook owners, or serve. No
root CMake target, executed hook installation, device capture or GPU
run has been verified. A matched focused relink and CPU preflight do
not imply a native output or pre-gate result.

## Fixed experiment

The CLI expects exactly `--model FILE --prompt STAGED58.csv --forced
FORCED32.csv --out FRESH`. Files must be canonical newline-terminated
decimal CSV; the two raw SHA-256 digests are built in from the exposed
JSON, not supplied by an override. An external verifier must still pin
and record the actual model, executable image, dependencies, and output
digests. Only the exact `STRATA_GPU_EXPERTS=9200` is accepted among
STRATA_/HERD_ settings. The driver independently inventories live
cached slots, checks the expected 9,200 count and
`73f0fcdbcfa784f5` FNV placement, and rechecks after every accepted
eval. This is one single-device resident 8,192-context HIP profile,
batch zero and no recorded/alternate paths; it is still a short
58+32 exposure, not a capacity or long sparse sample.

Execute prompt as 57 + 1, then 32 original forced singletons. Observe
only layer 3 and one query in each prompt eval: q=30 for the staged
call (which has also written q+1..56, never copied), then q=57 for the
short call. `mul_sigmoid` only observes while the matching original
attention/store scope is live and calls the original gate exactly
once; all other layers and all forced calls keep the original path.
The expected logit file is 33 × 248,320 finite float32 values
(32,778,240 bytes). A future external witness must require exit zero,
exactly two read receipts and the final DONE marker, and compare
the logit bytes against an independently built unhooked runner with
the identical engine/runtime objects, expert placement and fixture
schedule. The local max-abs and RMS against the same-backed FP64
oracle are diagnostic; staged FP16 intermediate arithmetic legitimately
differs, and no new numeric claim or threshold is introduced.

## Capture lifetime and prospective link

All address/stride validation precedes capture. At entry to the exact
scoped gate, the original native reader is already enqueued but the
gate has not run. Fence that stream, synchronously copy only Q and
native pre-gate output for the selected row plus K/V codes and scales
over [0,q+1), run the CPU oracle, and return without mutating any native
output or scratch. There is no native workspace crop. The directly
copied host payload is at most 95,872 bytes (plus comparator work);
nothing lends live input back to the GPU or stores a device pointer.
Report accepted capture only after the enclosing native eval returns
at its exact end and revalidates the expert placement. Errors are
fatal to the private process and are not a rollback.

For a future standalone private link: compile the driver plus
`qwen35_stage3_pregate.cpp` using pinned private Qwen HIP host flags;
link the corresponding no-main engine objects and HIP/BLAS/Dobby
libraries, with no production/private core module registrars. Preserve
the two native hook prologues using the existing private Qwen T.U.
padding/no-inline discipline. Add exactly
`-Wl,--wrap=_ZN6strata4poly11mul_sigmoidEPfPKfiiibPv` for the
separately compiled native gate call; do not Dobby-patch the gate
wrapper. Verify that the reference from pinned Qwen resolves to the
private wrapper and the real symbol remains distinct. The driver
preflights the two nonvirtual native member targets, replacement
targets and gate address for disjointness before patching; partial
install never leads to a replay. Do not link to the existing replay
image or qualify its previous artifacts for this candidate.

## Matched focused relink evidence

Build the same driver a second time with
`-DHERD_BFLA_STAGE3_NATIVE_CONTROL=1` and link without gate wrapping,
Dobby or any registrar. This is a separately linked original arm,
not a disabled observer in the same image. Both arms execute the
same source fixture/options/schedule/admission and use the exact same
shared engine object and library digests. A verified private build
inspected both ELF images: the Qwen35 attention call resolves to
the wrapper only in the observer and to the original gate in the
control, and both patched native targets have the expected 16-byte
entry padding. Negative host CLI checks in both images rejected
serve, unexpected environment settings and wrong token digests
before model opening or output reservation. A separately tested
receipt validator is included in the durable local build artifacts.
