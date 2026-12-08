"""Contract/regression tests; performance is reported separately, not asserted."""
import json
from pathlib import Path
import unittest
import numpy as np
import torch
from model import CLASSES, SYMBOL_TO_CLASS, load_model, normalize_windows
from prepare_dataset import SPLITS, subject, validate_splits
from predict import predict_window

HERE = Path(__file__).resolve().parent


class DemoTests(unittest.TestCase):
    def test_patient_split(self):
        validate_splits()
        self.assertIn("201", SPLITS["train"])
        self.assertIn("202", SPLITS["train"])
        self.assertNotIn(subject("202"), {subject(r) for r in SPLITS["test"]})

    def test_label_semantics(self):
        self.assertEqual(CLASSES, ("N", "S", "V"))
        self.assertEqual(SYMBOL_TO_CLASS["V"], 2)
        for excluded in ("+", "~", "L", "R", "F", "/", "Q"):
            self.assertNotIn(excluded, SYMBOL_TO_CLASS)

    def test_normalization(self):
        raw = np.arange(256, dtype=np.int16) - 128
        a = normalize_windows(raw)
        b = normalize_windows(raw.astype(np.int32) * 5 + 300)
        np.testing.assert_allclose(a, b, atol=1e-6)
        self.assertTrue(np.isfinite(normalize_windows(np.zeros(256))).all())

    def test_checkpoint_and_inference(self):
        model = load_model(HERE / "artifacts/beat_cnn_best.pth")
        with np.load(HERE / "artifacts/export_probes.npz") as data:
            result = predict_window(data["raw"][0], model)
        self.assertIn(result["class"], CLASSES)
        self.assertAlmostEqual(sum(result["scores"].values()), 1.0, places=5)
        self.assertEqual(tuple(model(torch.zeros(1, 1, 256)).shape), (1, 3))
        with self.assertRaises(ValueError):
            predict_window(np.zeros(256, dtype=np.int16), model)

    def test_actual_report(self):
        report = json.loads((HERE / "artifacts/evaluation.json").read_text())
        self.assertFalse(report["test_used_for_checkpoint_selection"])
        self.assertFalse(report["hardware_deployed"])
        matrix = np.array(report["test"]["confusion_matrix_true_rows_predicted_columns"])
        with np.load(HERE / "data/test.npz") as data:
            self.assertEqual(int(matrix.sum()), len(data["y"]))
        self.assertEqual(matrix.shape, (3, 3))


if __name__ == "__main__":
    torch.set_num_threads(4)
    unittest.main()
