"""Render measured results and package the demo without the full MIT-BIH data."""
import hashlib
import json
from pathlib import Path
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from model import CLASSES

HERE = Path(__file__).resolve().parent


def main():
    output = HERE / "artifacts"
    report = json.loads((output / "evaluation.json").read_text())
    matrix = np.array(report["test"]["confusion_matrix_true_rows_predicted_columns"])
    proportions = matrix / matrix.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    image = ax.imshow(proportions, vmin=0, vmax=1, cmap="Blues")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{matrix[i,j]:,}\n{proportions[i,j]:.1%}", ha="center", va="center",
                    color="white" if proportions[i,j] > .6 else "black")
    ax.set(xticks=range(3), yticks=range(3), xticklabels=CLASSES, yticklabels=CLASSES,
           xlabel="Predicted class", ylabel="Reference class",
           title="New-patient MIT-BIH test: 39,340 beats\nN: normal; S: supraventricular; V: ventricular")
    fig.colorbar(image, ax=ax, label="Fraction of each reference class")
    fig.savefig(output / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Confirm that this experiment did not replace the existing working files.
    project = Path(r"C:\Users\gorba\mtw\HRV_detection")
    preserved = project / "optimization/artifacts/preserved_sources.json"
    checks = {}
    if preserved.is_file():
        for relative, expected in json.loads(preserved.read_text()).items():
            actual = hashlib.sha256((project / relative).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Protected original changed: {relative}")
            checks[relative] = {"sha256": actual, "unchanged": True}
    (output / "original_pipeline_preserved.json").write_text(json.dumps(checks, indent=2))

    hashes = {}
    files = []
    for file in sorted(HERE.rglob("*")):
        if not file.is_file() or "__pycache__" in file.parts:
            continue
        relative = file.relative_to(HERE)
        if relative.parts[0] == "data" and file.name != "manifest.json":
            continue
        if file.suffix == ".dll" or file.name in ("weights_for_keras.npz", "file_hashes.json"):
            continue
        files.append(file)
        hashes[relative.as_posix()] = hashlib.sha256(file.read_bytes()).hexdigest()
    hash_path = output / "file_hashes.json"
    hash_path.write_text(json.dumps(hashes, indent=2))
    files.append(hash_path)
    destination = HERE.parent / "results/arrhythmia_demo_2026-10-22"
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "ECG_ARRHYTHMIA_DEMO.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for file in files:
            z.write(file, str(Path("arrhythmia_demo") / file.relative_to(HERE)))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Archive integrity failed")
    (destination / "archive_sha256.txt").write_text(hashlib.sha256(archive.read_bytes()).hexdigest())
    print(f"PACKAGE_OK: {archive}, {len(files)} files, {archive.stat().st_size} bytes")


if __name__ == "__main__":
    main()
