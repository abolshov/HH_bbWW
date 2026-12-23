#!/usr/bin/env python3
"""anaTupleDef.Initialize picks the gen-level decay of the second Higgs of a dataset.

Needs ROOT: run inside the analysis environment (source env.sh).
"""

import os
import sys
import types
import unittest

import pytest

pytestmark = pytest.mark.needs_root

ana_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ana_path not in sys.path:
    sys.path.insert(0, ana_path)
os.environ.setdefault("ANALYSIS_PATH", ana_path)

from AnaProd import anaTupleDef  # noqa: E402


def decay(dataset, process, process_type):
    setup = types.SimpleNamespace(
        datasets={dataset: {"process_name": process}},
        original_process=lambda name: name,
        phys_model=types.SimpleNamespace(listed_process_type=lambda name: process_type),
    )
    anaTupleDef.Initialize(setup, dataset)
    return anaTupleDef.has_gen_hvv, anaTupleDef.has_gen_htt


class GenHiggsDecay(unittest.TestCase):
    def test_decay(self):
        point = "kl_1p00_kt_1p00_c2_0p00"
        for args, expected in [
            (("s", "GluGluToRadion_bbWW_1L", "signals"), (True, False)),
            (("s", "GluGluToBulkGraviton_bbTauTau", "signals"), (False, True)),
            ((f"GluGlutoHHto2B2Tau_{point}", "HH", "backgrounds"), (False, True)),
            ((f"GluGlutoHHto2B2Vto2L2Nu_{point}", "HH", "backgrounds"), (True, False)),
            ((f"GluGlutoHHto2B2WtoLNu2Q_{point}", "HH", "backgrounds"), (True, False)),
            (("TTto2L2Nu", "TT", "backgrounds"), (False, False)),
        ]:
            with self.subTest(args=args):
                self.assertEqual(decay(*args), expected)

    def test_unregistered_signal(self):
        with self.assertRaisesRegex(RuntimeError, "signals_with_htt"):
            decay("s", "NewSignal", "signals")


if __name__ == "__main__":
    unittest.main()
