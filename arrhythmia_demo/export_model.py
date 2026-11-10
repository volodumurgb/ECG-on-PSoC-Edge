"""Static batch-1 ONNX export, plus held-out parity checks and MCU contract."""
import hashlib
import json
from pathlib import Path
import warnings

import numpy as np
import onnx
import onnxruntime as ort
import torch
from model import CLASSES, load_model, normalize_windows

HERE = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(4)
    output = HERE / "artifacts"
    model = load_model(output / "beat_cnn_best.pth")
    path = output / "beat_cnn.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        torch.onnx.export(model, torch.zeros(1, 1, 256), str(path), input_names=["ecg"],
                          output_names=["logits"], opset_version=17, dynamo=False, dynamic_axes=None)
    onnx.checker.check_model(onnx.load(path))
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    with np.load(HERE / "data/test.npz") as data:
        # Predetermined first 32 per class, not cherry-picked for agreement.
        indices = np.concatenate([np.flatnonzero(data["y"] == c)[:32] for c in range(3)])
        probes = normalize_windows(data["raw"][indices])[:, None, :]
        raw = data["raw"][indices].copy()
        labels = data["y"][indices].copy()
    with torch.inference_mode():
        expected = model(torch.from_numpy(probes)).numpy()
    actual = np.concatenate([session.run(None, {"ecg": row[None]})[0] for row in probes])
    np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
    if not np.array_equal(actual.argmax(1), expected.argmax(1)):
        raise ValueError("ONNX changed a predicted class")
    np.savez_compressed(output / "export_probes.npz", x=probes, logits=expected, raw=raw, y=labels)
    contract = {"input_shape": [1, 1, 256], "sample_rate": 200, "r_peak_position": 128,
                "preprocessing": "int16 -> float64 population z-score (epsilon 1e-8) -> float32",
                "output_shape": [1, 3], "output_type": "logits", "decision": "argmax of the 3 logits",
                "classes": dict(enumerate(CLASSES)), "N_definition": "annotation N only, not the full AAMI N group",
                "baseline_firmware_compatible_without_changes": False,
                "firmware_changes_required": ["3-float output buffer", "argmax instead of sigmoid threshold",
                                               "allow class ID 2 in CM33 IPC receiver", "update model artifact hashes"],
                "existing_firmware_modified": False, "hardware_deployed": False,
                "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "onnx_parity_samples": len(probes), "onnx_max_absolute_error": float(np.abs(actual - expected).max()),
                "onnx_class_agreement": 1.0}
    (output / "deployment_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    print("ONNX_PARITY_OK", json.dumps(contract))


if __name__ == "__main__":
    main()
