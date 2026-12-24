"""Deterministic, disjoint PTQ and evaluation subsets; never retrains a model."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from generate_dataset import OUTPUT as DATASET

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "optimization" / "artifacts"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DATASET / "X_data.npy")
    parser.add_argument("--labels", type=Path, default=DATASET / "y_data.npy")
    parser.add_argument("--calibration", type=int, default=1024)
    parser.add_argument("--evaluation", type=int, default=512)
    args = parser.parse_args()
    for path in (args.features, args.labels):
        if not path.is_file(): parser.error(f"{path} not found; create it with generate_dataset.py")
    x = np.load(args.features, mmap_mode="r")
    y = np.load(args.labels, mmap_mode="r").reshape(-1)
    if x.shape != (len(y), 1, 256) or set(np.unique(y)) != {0,1}:
        raise ValueError("Expected existing normalized binary dataset [N,1,256]")
    if args.calibration < 2 or args.evaluation < 2: raise ValueError("At least two samples required")
    rng = np.random.default_rng(20261022)
    calibration, evaluation = [], []
    for value in (0,1):
        indexes = rng.permutation(np.flatnonzero(y == value))
        nc = args.calibration//2 + (value == 1)* (args.calibration%2)
        ne = args.evaluation//2 + (value == 1)* (args.evaluation%2)
        if nc + ne > len(indexes): raise ValueError("Dataset too small")
        calibration.extend(indexes[:nc].tolist())
        evaluation.extend(indexes[nc:nc+ne].tolist())
    calibration, evaluation = rng.permutation(calibration), rng.permutation(evaluation)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for name, indexes in (("calibration", calibration), ("evaluation",evaluation)):
        features = np.asarray(x[indexes], dtype=np.float32)
        if not np.isfinite(features).all(): raise ValueError("Nonfinite data")
        np.savez(ARTIFACTS/f"{name}.npz", x=features, y=y[indexes], indexes=indexes)
        # Native TFLite shape; DEEPCRAFT NPZ default-format specifies NHWC.
        np.savez(ARTIFACTS/f"{name}_nhwc.npz", x=features.transpose(0,2,1), y=y[indexes].reshape(-1,1))
    evaluation_x = np.asarray(x[evaluation], dtype=np.float64)
    gain = 1024.0
    raw = np.rint(evaluation_x * gain)
    if (raw < -32768).any() or (raw > 32767).any():
        raise ValueError("Pseudo-ADC conversion would clip evaluation data")
    raw = raw.astype("<i2")
    # Include identical preprocessing/ADC-roundtrip in all three target runs.
    z = (raw - raw.mean(axis=-1,keepdims=True)) / (raw.std(axis=-1,keepdims=True)+1e-8)
    np.savez(ARTIFACTS/"evaluation_target.npz", raw=raw, x=z.astype(np.float32), y=y[evaluation], indexes=evaluation)
    metadata = {"seed":20261022, "calibration":len(calibration), "evaluation":len(evaluation),
                "calibration_evaluation_disjoint":not bool(set(calibration)&set(evaluation)),
                "calibration_indexes_sha256":hashlib.sha256(calibration.tobytes()).hexdigest(),
                "evaluation_indexes_sha256":hashlib.sha256(evaluation.tobytes()).hexdigest(),
                "source_features":args.features.name, "source_labels":args.labels.name,
                "label_semantics":{"0":"R absent", "1":"R present"},
                "clinical_anomaly_labels":False, "training_overlap":"unknown; checkpoint has no split provenance",
                "pseudo_adc_gain":gain, "pseudo_adc_clipped":False}
    (ARTIFACTS/"dataset_manifest.json").write_text(json.dumps(metadata,indent=2))
    print(json.dumps(metadata,indent=2))

if __name__ == "__main__": main()
