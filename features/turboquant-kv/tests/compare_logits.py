#!/usr/bin/env python3
"""Compare teacher-forced native-endian binary32 logits without NumPy.

Example: compare_logits.py reference.bin candidate.bin --vocab 248320
Each input contains consecutive vocabulary-sized rows: prompt, then decode steps.
Run sage_logits with the same model and token IDs under HERD_MODULES=none
and HERD_MODULES=turboquant-kv respectively.
"""
import argparse
import array
import math
import os
import sys


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def nonnegative_float(value):
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise argparse.ArgumentTypeError("must be a finite nonnegative number")
    return number


def fraction(value):
    number = nonnegative_float(value)
    if number > 1:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def read_row(stream, vocab, path, index):
    row = array.array("f")
    try:
        row.fromfile(stream, vocab)
    except EOFError as exc:
        raise ValueError(f"{path}: short read at sample {index}") from exc
    if any(not math.isfinite(x) for x in row):
        raise ValueError(f"{path}: non-finite logit in sample {index}")
    return row


def compare(reference, candidate):
    rmax, cmax = max(reference), max(candidate)
    rsum = math.fsum(math.exp(x - rmax) for x in reference)
    csum = math.fsum(math.exp(x - cmax) for x in candidate)
    # Differences are formed after subtracting the maxima to avoid cancellation
    # when logits have large common offsets. Underflowed probabilities contribute 0.
    kl = math.fsum(math.exp(r - rmax) / rsum * ((r - rmax) - (c - cmax))
                   for r, c in zip(reference, candidate)) + math.log(csum) - math.log(rsum)
    top_match = reference.index(rmax) == candidate.index(cmax)
    return max(0.0, kl), top_match


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", help="module-off logits file")
    parser.add_argument("candidate", help="module-on logits file")
    parser.add_argument("--vocab", type=positive_int, required=True, help="vocabulary size printed by sage_logits")
    parser.add_argument("--max-mean-kl", type=nonnegative_float, default=0.01)
    parser.add_argument("--max-kl", type=nonnegative_float, default=0.1, help="maximum per-sample KL")
    parser.add_argument("--min-top1-match", type=fraction, default=0.95, help="minimum matching sample fraction")
    args = parser.parse_args()
    try:
        if array.array("f").itemsize != 4:
            raise ValueError("this Python does not use 4-byte floats")
        ref_size = os.path.getsize(args.reference)
        cand_size = os.path.getsize(args.candidate)
        row_size = args.vocab * 4
        if ref_size != cand_size:
            raise ValueError(f"file sizes differ: {ref_size} and {cand_size} bytes")
        if ref_size % row_size:
            raise ValueError(f"file size {ref_size} is not a multiple of row size {row_size}")
        count = ref_size // row_size
        if count < 2:
            raise ValueError(f"at least two samples are required, found {count}")
        kls = []
        matches = 0
        with open(args.reference, "rb") as ref, open(args.candidate, "rb") as cand:
            for i in range(count):
                kl, match = compare(read_row(ref, args.vocab, args.reference, i),
                                    read_row(cand, args.vocab, args.candidate, i))
                kls.append(kl)
                matches += match
            if ref.read(1) or cand.read(1):
                raise ValueError("input file grew during comparison")
        mean_kl, max_kl, top1 = math.fsum(kls) / count, max(kls), matches / count
        print(f"samples={count} vocab={args.vocab} mean_kl={mean_kl:.9g} max_kl={max_kl:.9g} top1_match={top1:.9g} ({matches}/{count})")
        failures = []
        if mean_kl > args.max_mean_kl:
            failures.append(f"mean KL {mean_kl:.9g} > {args.max_mean_kl:.9g}")
        if max_kl > args.max_kl:
            failures.append(f"max KL {max_kl:.9g} > {args.max_kl:.9g}")
        if top1 < args.min_top1_match:
            failures.append(f"top-1 match {top1:.9g} < {args.min_top1_match:.9g}")
        if failures:
            print("FAIL: " + "; ".join(failures), file=sys.stderr)
            return 1
        print("PASS")
        return 0
    except (OSError, ValueError, OverflowError) as exc:
        print(f"compare_logits: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
