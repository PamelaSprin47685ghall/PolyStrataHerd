# LeapQuant pending-prefix representation

A Window snapshot preserves the boundary bytes/scales/compensators, logical
boundary position and every update after it. Copying shares an immutable
boundary and copies only the journal; it does not requantize. Transaction starts
at the supplied committed snapshot. It bounds the pending count and advances
copies, publishing a tentative version only after successful encoding. Keeping
prefix n returns exactly version n. Keeping before a crossed boundary cannot
publish its new residual; keeping across it retains the prepared boundary with
the right suffix. Invalid input or a failed boundary update leaves the prior
state unchanged. This is a value-model contract; engine threads, FP32
convolution history, on-disk serialization and device bank events are not
implemented or implied. A live engine adapter must publish their state
atomically with the matching representation.
