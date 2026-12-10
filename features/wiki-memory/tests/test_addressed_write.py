from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from wiki_memory import addressed_write
from wiki_memory.model_image import PageData


class AddressedWriteTests(unittest.TestCase):
    def test_persistent_state_captured_before_donor_prefill(self):
        base, receipt, donor = (1, 2), (1, 2, 3, 4), (5, 6, 7)
        observed = []
        engine = SimpleNamespace(max_context=32)

        def reader(_program, path, *args, **kwargs):
            (path / "donor.raw").write_bytes(b"index")
            return nullcontext({})

        def save_state(_engine, offset, target):
            observed.append(("save", offset))
            target.write_bytes(b"real state")

        def save_rows(_engine, count, target):
            observed.append(("rows", count))
            target.write_bytes(b"row data")

        page = PageData(5, "kv", "index")
        with patch.multiple(addressed_write,
            addressed_reader=reader,
            import_image=lambda _engine, prefix: observed.append(("import", prefix)),
            prefill_suffix=lambda _engine, have, want: observed.append(("prefill", have, want)),
            export_state=save_state, export_rows=save_rows,
            read_tape=lambda *args, **kwargs: (np.zeros((1,)), None, (2, 4, 0, 0, 0)),
            stage_page=lambda *args: ("a" * 64, page),
        ):
            depot = SimpleNamespace(put=lambda source: source.read())
            result = addressed_write.advance(
                depot, SimpleNamespace(layout=base), base, receipt, Path("reader"),
                lambda _: nullcontext(SimpleNamespace(engine=engine)), repair=donor,
            )
        self.assertEqual(observed, [
            ("import", base),
            ("prefill", base, receipt),
            ("save", len(receipt)),
            ("prefill", receipt, receipt + donor),
            ("rows", len(receipt + donor) - len(base)),
        ])
        self.assertEqual(result.state, b"real state")
        self.assertEqual(result.page, page)
