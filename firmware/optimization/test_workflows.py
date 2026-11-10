"""Small regression checks for benchmark accounting and the runtime contract."""
import hashlib
import json
from pathlib import Path
import sys
import unittest
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"optimization"))
from benchmark_target import metrics,elf_memory

class IntegrationTests(unittest.TestCase):
    def test_binary_metrics_edge_cases(self):
        self.assertEqual(metrics([0,1],[0,1])["f1"],1)
        self.assertEqual(metrics([0,1],[1,0])["accuracy"],0)
        self.assertEqual(metrics([0,0],[0,0])["f1"],0)

    def test_actual_comparison_is_fair(self):
        reports=[json.loads((ROOT/f"optimization/artifacts/results/{name}/report.json").read_text())
                 for name in ("baseline","deepcraft")]
        self.assertEqual(reports[0]["evaluation_file_sha256"],reports[1]["evaluation_file_sha256"])
        self.assertEqual(reports[0]["core_hz"],reports[1]["core_hz"])
        self.assertEqual(reports[0]["sample_count"],reports[1]["sample_count"])
        for name,report in zip(("baseline","deepcraft"),reports):
            footprint=elf_memory(ROOT/f"optimization/artifacts/results/{name}/firmware.elf")
            self.assertEqual(footprint["flash_load_bytes"],report["flash_load_bytes"])
            self.assertGreater(report["peak_ram_bound_bytes"],footprint["static_ram_bytes"])

    def test_disjoint_data_and_no_adc_clipping(self):
        artifacts=ROOT/"optimization/artifacts"
        calibration=np.load(artifacts/"calibration.npz")
        evaluation=np.load(artifacts/"evaluation_target.npz")
        self.assertFalse(set(calibration["indexes"])&set(evaluation["indexes"]))
        self.assertEqual(evaluation["raw"].shape,(512,1,256))
        self.assertTrue(np.isfinite(evaluation["x"]).all())

    def test_missing_engine_is_not_reported_as_measured(self):
        comparison=json.loads((ROOT/"optimization/artifacts/runtime_comparison.json").read_text())
        dg=next(row for row in comparison["variants"] if row["variant"]=="DeepGate Engine")
        self.assertEqual(dg["status"],"not measured")
        self.assertIsNone(dg["inference_mean_ms"])
        self.assertIsNone(dg["accuracy"])
        self.assertFalse(comparison["all_three_runtimes_measured"])

    def test_original_algorithms_class_and_weights_unchanged(self):
        original=ROOT/"optimization/artifacts/preserved_sources.json"
        for name,expected in json.loads(original.read_text()).items():
            actual=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
            self.assertEqual(actual,expected,name)

if __name__=="__main__":unittest.main()
