# Minimum incremental q51 shadow merge evidence

The completed q51 archive contains the source/launcher manifest, native and
observer transcripts, both original logit arrays, and the Q15 bytes and seven
typed descriptors from the committed layer-39 KV-head-1 prefix. It does not
contain either source FP32 row payloads or packed K/V row payloads. It cannot
reconstruct those from the logits, attest reader order, or prove this model's
arena actually ran through device merge. The prior three-row device fixture
and real synthetic two-stream handoff answer separate questions, not this gap.

## Cheapest next circle of evidence

1. Bind the future reader to the same checked arena owner, committed horizon
   [0,52), and exact four slices per tile. Validate offsets with independent
   layout/source arithmetic. The old device witness hardcodes a two-row
   tile; the archived q51 descriptors instead specify six 8-row tiles and
   one 4-row tile. Don't silently pass those descriptors to a kernel that
   rejects counts above two. A changed tile-size implementation warrants a
   tiny packed same-domain boundary case (8+1 rows, unique tags across the
   boundary), not a repeat of the q51 model bind. If row mapping is still
   uncertain, use neighboring prefixes that straddle a paired K/V swap;
   the final single-frontier value is permutation-insensitive in this case.
   This bounded synthetic step is now covered by the guarded 9-row HIP
   witness in `NATIVE-SAW-DEVICE-MERGE-CONTRACT.md`. It does not cover
   q51's native packed lineage or its four-row final tile.
2. To establish actual model content lineage, capture only head 1 from the
   original layer-39 stores on the owning stream, tagging each pre-pack
   source row independently by its accepted absolute index. Fence before
   scratch reuse; permit no missing/duplicate/stale row. At committed 52,
   capture the same head's four packed planes from the exact shadow arena,
   using an independently calculated absolute map, not a digest copied
   from the consumer. Widths are 128/8/256/16 packed bytes per row; source
   material is 52 × 2 × 256 F32, packed evidence 52 × 408 bytes, plus
   Q and output. Keep those observations separately identified. Compare the
   source-derived encoding to the packed evidence with the actual format
   rules (including quantization/FP16 scale and defined ties). Report
   discrepancies rather than inventing exact host–device encoding parity.
   The same-packed CPU oracle separately compares decoded attention to the
   eventual device merge; it cannot independently rule out a shared
   upstream ordering error. See `NATIVE-SAW-Q51-SOURCE-OBSERVATION.md`
   for the reviewed producer tap, byte extents, and minimal fence receipt.
3. Only when a model-backed device claim is needed, collect the missing
   evidence in one opt-in observed arm of the existing short 20+32 fixture:
   store one immutable q51 Q15, read one committed layer-39 head-1 prefix,
   launch one shadow-only merge, materialize one detached D256 pre-gate
   result on a last-use fence, and compare it with the independent
   same-packed reconstruction. Check the exact terminal row count/status,
   matching unchanged binding and path, bounded scratch and original logits.
   Exit or fence ambiguity must never publish or permit backing reuse.
   Reuse the verified original logit control when native object/route,
   fixture, model descriptor and expert schedule are unchanged. That
   comparison is to an archived control, not a new same-image native arm;
   if a strict same-image claim is essential, only that missing arm is
   separately needed. Preserve the existing q51 typed-bind receipt rather
   than rerunning it. No cap change, production substitution, full-vocab
   optimized parity, full-model quality or speed conclusion follows.

## Static four-row tail check

The captured q51 partition is six full tiles plus [48,52). In the
standalone adapter the decoder is passed count four and start zero from
already-offset tile base pointers. Each of its four blocks writes its
own status slot; only successful blocks write a 256-element F16 row.
The merge only reads relative rows 0–3 and valid decoded K, carrying
the absolute start separately. The exact
required slice extents in code/scale order are 512/32/1792/112 bytes
(the last two account for the other physical head between successive
rows). The device admission predicate checks both `next==48` and
`count==min(8,52-48)`; each success advances by exactly the admitted
count, and only a non-error next row of 52 can prepare a result.
This is a review of the present adapter, with same-stream ordering and
valid backing assumed. It neither observes an actual four-row device
tail nor attests the real model's packed bytes. The one-row synthetic
tail already checks that the merge does not consume stale trailing
slots; another synthetic tail is not needed just to reconfirm the
count-bounded loops.
