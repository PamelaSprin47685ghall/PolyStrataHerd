"""RED contract tests for the future tools/xiyou_tick_parse.py module.

Pinned contract (kept here so implementation and tests share one source):

* ``parse_full512_ticks(ticks, warmup_generated=8, expected_n=512)``:
  - ``ticks`` is an ordered sequence of ``(time_ns: int, line: str)``.
  - Relevant stdout line forms::

        T <id>                       # solo token, or the pending BGEN first token
        BT <slot> <id>               # B=2 continuation token for slot 0/1
        BADM <slot> <goes_on>        # binds the single pending T to <slot>
        BDONE <slot> <produced> <finish> <ms>
        DONE <generated> ...         # fields after <generated> are ignored

  - The four ``DONE`` lines in the stream must have generated counts exactly
    ``[warmup_generated, expected_n, 1, 1]`` in that order.
  - Solo tokens are the ``T`` lines strictly between the warmup ``DONE`` and
    the solo ``DONE``.  Their count must equal ``expected_n``.
  - After the solo ``DONE``, scan the remaining lines once:
      * ``T`` records the single pending first token ``(time_ns, id)``.  A
        second ``T`` before its ``BADM`` raises ``ValueError``.
      * ``DONE`` lines are ignored and do not clear the pending T.
      * ``BADM <slot> <goes_on>`` consumes the pending T and records it as that
        slot's first token/time.  A BADM with no pending T raises ``ValueError``.
      * ``BT <slot> <id>`` appends the token and its line timestamp to that
        slot.
      * ``BDONE <slot> <produced> ...`` requires ``produced`` to equal the
        number of tokens received for that slot and closes the slot.
      * Success requires both slots closed with exactly ``expected_n`` tokens.
  - Returns exactly::

        {"solo": {"ids": [...], "times_ns": [...]},
         "slots": [{"ids": [...], "times_ns": [...]},
                   {"ids": [...], "times_ns": [...]}],
         "complete_counts": [expected_n, expected_n, expected_n]}

  - Any malformed/missing event, count mismatch, bad ``BDONE`` produced value,
    or wrong ``DONE`` generated-value sequence raises ``ValueError``.

* ``slot_tps(times_ns)``:
  - Returns ``(len(times_ns) - 1) * 1_000_000_000 / (times_ns[-1] - times_ns[0])``.
  - On monotonic timestamps this equals ``(n - 1) * 1000 / sum(gaps_ms)``;
    for 512 tokens this is ``511000 / sum(gaps_ms)``.
  - Requires at least two strictly increasing timestamps; duplicate or
    non-monotonic timestamps raise ``ValueError``.
"""

import inspect
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Expected RED until tools/xiyou_tick_parse.py is implemented: ImportError here.
from xiyou_tick_parse import parse_full512_ticks, slot_tps


def _valid_case_a_ticks():
    """Normal B=2 stream: warmup, solo, BGEN first T + DONE + BADM, interleaved BT/BDONE."""
    return [
        (100, "T 900"),
        (110, "T 901"),
        (120, "DONE 2 288 0.0 0.0 length 0 0 0"),
        (130, "T 11"),
        (140, "T 12"),
        (150, "T 13"),
        (160, "T 14"),
        (170, "DONE 4 288 0.0 0.0 length 0 0 0"),
        (180, "T 101"),
        (185, "DONE 1 288 0.0 0.0 length 0 0 0"),
        (190, "BADM 0 1"),
        (200, "T 201"),
        (205, "DONE 1 288 0.0 0.0 length 0 0 0"),
        (210, "BADM 1 1"),
        (220, "BT 0 102"),
        (230, "BT 1 202"),
        (240, "BT 0 103"),
        (250, "BT 1 203"),
        (260, "BT 1 204"),
        (270, "BT 0 104"),
        (280, "BDONE 0 4 length 1.0"),
        (290, "BDONE 1 4 length 1.1"),
    ]


def _replace_line(ticks, timestamp, new_line):
    replaced = False
    out = []
    for t, line in ticks:
        if t == timestamp:
            out.append((t, new_line))
            replaced = True
        else:
            out.append((t, line))
    if not replaced:
        raise AssertionError(f"timestamp {timestamp} not present")
    return out


class XiyouTickParseContractTest(unittest.TestCase):
    def test_default_parameter_shape(self):
        sig = inspect.signature(parse_full512_ticks)
        self.assertEqual(list(sig.parameters), ["ticks", "warmup_generated", "expected_n"])
        self.assertEqual(sig.parameters["warmup_generated"].default, 8)
        self.assertEqual(sig.parameters["expected_n"].default, 512)

        tps_sig = inspect.signature(slot_tps)
        self.assertEqual(list(tps_sig.parameters), ["times_ns"])

    def test_a_normal_interleaved_stream_exact_result(self):
        result = parse_full512_ticks(
            _valid_case_a_ticks(), warmup_generated=2, expected_n=4
        )
        self.assertEqual(
            result,
            {
                "solo": {
                    "ids": [11, 12, 13, 14],
                    "times_ns": [130, 140, 150, 160],
                },
                "slots": [
                    {
                        "ids": [101, 102, 103, 104],
                        "times_ns": [180, 220, 240, 270],
                    },
                    {
                        "ids": [201, 202, 203, 204],
                        "times_ns": [200, 230, 250, 260],
                    },
                ],
                "complete_counts": [4, 4, 4],
            },
        )

    def test_b_real_serial_first_t_done_badm_binding_exact_result(self):
        ticks = [
            (100, "T 900"),
            (110, "T 901"),
            (120, "DONE 2 288 0.0 0.0 length 0 0 0"),
            (130, "T 11"),
            (140, "T 12"),
            (150, "T 13"),
            (160, "T 14"),
            (170, "DONE 4 288 0.0 0.0 length 0 0 0"),
            (180, "T 301"),
            (182, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (190, "BADM 1 1"),
            (200, "T 401"),
            (202, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (210, "BADM 0 1"),
            (220, "BT 1 302"),
            (225, "BT 0 402"),
            (230, "BT 1 303"),
            (235, "BT 0 403"),
            (240, "BT 0 404"),
            (245, "BT 1 304"),
            (250, "BDONE 0 4 length 1.2"),
            (260, "BDONE 1 4 length 1.3"),
        ]
        result = parse_full512_ticks(ticks, warmup_generated=2, expected_n=4)
        self.assertEqual(
            result,
            {
                "solo": {
                    "ids": [11, 12, 13, 14],
                    "times_ns": [130, 140, 150, 160],
                },
                "slots": [
                    {
                        "ids": [401, 402, 403, 404],
                        "times_ns": [200, 225, 235, 240],
                    },
                    {
                        "ids": [301, 302, 303, 304],
                        "times_ns": [180, 220, 230, 245],
                    },
                ],
                "complete_counts": [4, 4, 4],
            },
        )

    def test_c_bdone_produced_mismatch_raises_value_error(self):
        for bad_produced in (3, 5):
            with self.subTest(bad_produced=bad_produced):
                ticks = [
                    (
                        t,
                        f"BDONE 0 {bad_produced} length 1.0"
                        if line.startswith("BDONE 0 ")
                        else line,
                    )
                    for t, line in _valid_case_a_ticks()
                ]
                with self.assertRaises(ValueError):
                    parse_full512_ticks(ticks, warmup_generated=2, expected_n=4)

    def test_d_missing_bdone_or_only_one_slot_raises_value_error(self):
        # Slot 1 got all tokens but its BDONE is absent.
        missing_slot1_bdone = [
            (t, line)
            for t, line in _valid_case_a_ticks()
            if not line.startswith("BDONE 1 ")
        ]
        with self.assertRaises(ValueError):
            parse_full512_ticks(
                missing_slot1_bdone, warmup_generated=2, expected_n=4
            )

        # All four DONE generated values remain [2,4,1,1], but slot 1 never
        # receives any token or BDONE.
        only_slot0 = [
            (100, "T 900"),
            (110, "T 901"),
            (120, "DONE 2 288 0.0 0.0 length 0 0 0"),
            (130, "T 11"),
            (140, "T 12"),
            (150, "T 13"),
            (160, "T 14"),
            (170, "DONE 4 288 0.0 0.0 length 0 0 0"),
            (180, "T 501"),
            (185, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (190, "BADM 0 1"),
            (195, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (200, "BT 0 502"),
            (210, "BT 0 503"),
            (220, "BT 0 504"),
            (230, "BDONE 0 4 length 1.0"),
        ]
        with self.assertRaises(ValueError):
            parse_full512_ticks(only_slot0, warmup_generated=2, expected_n=4)

    def test_e_done_generated_sequence_mismatch_raises_value_error(self):
        # Missing one of the two BGEN DONE 1 lines.
        missing_one = [
            (t, line)
            for t, line in _valid_case_a_ticks()
            if not (t == 205 and line.startswith("DONE 1 "))
        ]
        self.assertEqual(len(missing_one), len(_valid_case_a_ticks()) - 1)
        with self.assertRaises(ValueError):
            parse_full512_ticks(missing_one, warmup_generated=2, expected_n=4)

        # Solo DONE claims 5 generated tokens while expected_n is 4.
        bad_solo_count = _replace_line(
            _valid_case_a_ticks(), 170, "DONE 5 288 0.0 0.0 length 0 0 0"
        )
        with self.assertRaises(ValueError):
            parse_full512_ticks(
                bad_solo_count, warmup_generated=2, expected_n=4
            )

    def test_f_badm_without_pending_t_raises_value_error(self):
        # No pending T at the very first BADM.
        no_first_pending = [
            (100, "T 900"),
            (110, "T 901"),
            (120, "DONE 2 288 0.0 0.0 length 0 0 0"),
            (130, "T 11"),
            (140, "T 12"),
            (150, "T 13"),
            (160, "T 14"),
            (170, "DONE 4 288 0.0 0.0 length 0 0 0"),
            (180, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (185, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (190, "BADM 0 1"),
        ]
        with self.assertRaises(ValueError):
            parse_full512_ticks(
                no_first_pending, warmup_generated=2, expected_n=4
            )

        # First BADM consumes the only pending T; second BADM has none.
        exhausted_pending = [
            (100, "T 900"),
            (110, "T 901"),
            (120, "DONE 2 288 0.0 0.0 length 0 0 0"),
            (130, "T 11"),
            (140, "T 12"),
            (150, "T 13"),
            (160, "T 14"),
            (170, "DONE 4 288 0.0 0.0 length 0 0 0"),
            (180, "T 501"),
            (185, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (190, "BADM 0 1"),
            (195, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (200, "BADM 1 1"),
        ]
        with self.assertRaises(ValueError):
            parse_full512_ticks(
                exhausted_pending, warmup_generated=2, expected_n=4
            )

    def test_g_solo_token_count_mismatch_raises_value_error(self):
        # Remove one solo T while the solo DONE still claims expected_n=4.
        ticks = [
            (t, line)
            for t, line in _valid_case_a_ticks()
            if t != 150
        ]
        with self.assertRaises(ValueError):
            parse_full512_ticks(ticks, warmup_generated=2, expected_n=4)

    def test_h_slot_tps_exact_nonuniform_and_gap_equivalence(self):
        times = [1_000_000_000, 1_200_000_000, 1_700_000_000, 2_100_000_000]
        got = slot_tps(times)

        # Hand calculation: span = 1.1 s, three intervals -> 3 / 1.1 tok/s.
        self.assertAlmostEqual(got, 3_000_000_000 / 1_100_000_000, places=12)
        self.assertAlmostEqual(got, 2.727272727272727, places=12)

        gaps_ms = [(b - a) / 1_000_000.0 for a, b in zip(times, times[1:])]
        self.assertEqual(gaps_ms, [200.0, 500.0, 400.0])
        self.assertEqual(sum(gaps_ms), 1100.0)
        self.assertAlmostEqual(
            got, (len(times) - 1) * 1000.0 / sum(gaps_ms), places=12
        )

        # Exact binary-friendly example: two intervals spanning 1.0 s.
        self.assertEqual(
            slot_tps([0, 250_000_000, 1_000_000_000]), 2.0
        )

    def test_i_slot_tps_rejects_non_monotonic_or_duplicate_timestamps(self):
        invalid_cases = {
            "duplicate_middle": [0, 100, 100],
            "duplicate_start": [0, 0, 100],
            "decreasing": [0, 200, 100],
            "equal_two": [100, 100],
        }
        for name, times in invalid_cases.items():
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    slot_tps(times)

    def test_j_two_pending_t_without_badm_raises_value_error(self):
        ticks = [
            (100, "T 900"),
            (110, "T 901"),
            (120, "DONE 2 288 0.0 0.0 length 0 0 0"),
            (130, "T 11"),
            (140, "T 12"),
            (150, "T 13"),
            (160, "T 14"),
            (170, "DONE 4 288 0.0 0.0 length 0 0 0"),
            (180, "T 301"),
            (190, "T 401"),
            (195, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (200, "BADM 0 1"),
            (205, "DONE 1 288 0.0 0.0 length 0 0 0"),
            (210, "BADM 1 1"),
        ]
        with self.assertRaises(ValueError):
            parse_full512_ticks(ticks, warmup_generated=2, expected_n=4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
