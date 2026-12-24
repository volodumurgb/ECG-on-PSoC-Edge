#!/usr/bin/env python3
"""Export the existing model unchanged, verify parity, then generate CM55 assets.

ML Pack 3.x accepts TFLite, not ONNX. Float32 keeps the trained network's
arithmetic; no quantization/retraining or replacement architecture is used.
--onnx-only works with the PC's existing PyTorch installation.
--conversion-python allows an isolated Python 3.12 onnx2tf environment.
The .mtbml CLI is: ml-configurator-cli -c design.mtbml --convert -o mtb_ml_gen
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = ROOT/"model_artifacts"/"user_ecg_net.py"
DEFAULT_WEIGHTS = ROOT/"model_artifacts"/"ecg_model_best.pth"
ML_LIBRARY_REFS = {
    "ml-middleware": "da0fc9fe22e8cac5f97e7f330d85e59f9126f57f",
    "ml-tflite-micro": "424235ab9eb882e21cd1958ab0594e58ed0f218b",
}

def export_pytorch_to_onnx(model, dummy_input, destination="ecg_cnn.onnx"):
    """Static batch=1 and exact [1,1,256]; never alter forward() or weights."""
    if tuple(dummy_input.shape) != (1, 1, 256) or dummy_input.dtype != torch.float32:
        raise ValueError("Expected float32 dummy_input with shape [1,1,256]")
    if any(module.training for module in model.modules()):
        raise ValueError("Call model.eval() before export")
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, dummy_input, str(path), export_params=True,
                      input_names=["ecg"], output_names=["classification"],
                      opset_version=17, dynamic_axes=None, dynamo=False,
                      do_constant_folding=True)
    import onnx
    import onnxruntime as ort
    graph = onnx.load(str(path))
    onnx.checker.check_model(graph)
    shape = [dimension.dim_value for dimension in graph.graph.input[0].type.tensor_type.shape.dim]
    if shape != [1, 1, 256]: raise ValueError(f"Unexpected ONNX input {shape}")
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    probes = validation_inputs()
    reference = []
    for probe in probes:
        with torch.inference_mode():
            expected = model(torch.from_numpy(probe)).cpu().numpy()
        actual = session.run(None, {"ecg": probe})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        if expected.shape != (1, 1): raise ValueError("Expected one sigmoid output")
        reference.append(expected)
    np.savez(path.with_suffix(".validation.npz"), inputs=probes,
             outputs=np.stack(reference))
    return path

def validation_inputs():
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(32, 1, 1, 256)).astype(np.float64)
    raw = (raw - raw.mean(axis=-1, keepdims=True)) / (raw.std(axis=-1, keepdims=True) + 1e-8)
    raw[0] = 0
    raw[1, 0, 0] = np.sin(np.arange(256) * 0.1)
    return raw.astype(np.float32)

def load_existing_model(source, weights):
    # Extract ONLY the user's class. Importing pipeline.py would launch its
    # benchmarking, create directories, and load unrelated dependencies.
    tree = ast.parse(source.read_text(encoding="utf-8-sig"), filename=str(source))
    classes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ECGNet"]
    if len(classes) != 1: raise ValueError("Expected exactly one existing ECGNet class")
    namespace = {"torch": torch, "nn": nn}
    module = ast.Module(body=classes, type_ignores=[])
    exec(compile(module, str(source), "exec"), namespace)
    model = namespace["ECGNet"]().cpu()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
    model.eval()
    return model

def find_ml_cli(explicit=None):
    if explicit:
        path = Path(explicit).resolve()
        if path.is_file(): return path
        raise FileNotFoundError(f"ML CLI missing: {path}")
    on_path = shutil.which("ml-configurator-cli")
    if on_path: return Path(on_path)
    home = Path.home()
    for directory in (home/"ModusToolbox"/"packs", home/"Infineon"/"Tools"):
        matches = sorted(directory.glob("**/ml-configurator-cli.exe"))
        if matches: return matches[-1]
    raise FileNotFoundError("Install ModusToolbox Machine Learning Pack 3.x; ml-configurator-cli is absent")

def convert_and_check(onnx_path, output, conversion_python):
    # Separate process avoids loading converter dependencies into PyTorch.
    subprocess.run([str(conversion_python), str(ROOT/"convert_onnx.py"),
                    str(onnx_path), str(output)], check=True, timeout=300)
    converted = output/"ecg_cnn.tflite"
    if not converted.is_file(): raise FileNotFoundError(converted)
    return converted

def write_config(tflite, path):
    config = {
        "app": "ML", "filetype": "modustoolbox-ml-configurator", "formatVersion": "3",
        "lastSavedWith": "ML Configurator", "lastSavedWithVersion": "3.0.0",
        "toolsPackage": "ModusToolbox Machine Learning Pack 3.0.0",
        "name": "ECG_CNN", "target": "PSE84_M55_U55", "output_dir": "mtb_ml_gen",
        "calibration_data": {"active_state": False, "feat_col_count": 256,
                             "feat_col_first": 0, "input_calibration_type": "NPZ",
                             "input_format": "JPEG", "path": ""},
        "model": {"model_task": "CLASSIFICATION", "path": Path(os.path.relpath(tflite, path.parent)).as_posix(),
                  "optimization_tflm": False, "sparsity_tflm": False,
                  "tflm_model_quantization": "FLOAT", "verbose_output": False,
                  "quantization": {"float32": True, "int8x8": False, "int16x8": False}},
        "validation": {"feat_col_count": 256, "feat_col_first": 0,
                       "input_type": "NPZ", "input_format": "JPEG", "max_samples": 32,
                       "path": "", "target": {"target_baud_rate": 115200,
                                               "target_quantization": "float32"},
                       "quantization": {"float32": False, "int8x8": False, "int16x8": False}}
    }
    path.write_text(json.dumps(config, indent=2), encoding="utf-8")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--onnx-only", action="store_true")
    parser.add_argument("--ml-cli")
    parser.add_argument("--require-ml-cli", action="store_true",
                        help="Fail instead of embedding validated TFLite when ML Pack is absent")
    parser.add_argument("--conversion-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    try:
        enabled = ROOT/"shared"/"ecg_model_enabled.h"
        if not args.onnx_only:
            enabled.write_text("#ifndef ECG_MODEL_ENABLED_H\n#define ECG_MODEL_ENABLED_H\n#define ECG_ENABLE_CNN 0\n#endif\n")
        model = load_existing_model(args.source, args.weights)
        output = ROOT/"model_artifacts"
        output.mkdir(exist_ok=True)
        path = export_pytorch_to_onnx(model, torch.zeros(1, 1, 256), output/"ecg_cnn.onnx")
        print(f"ONNX_PARITY_OK: {path}")
        if args.onnx_only: return 0
        tflite = convert_and_check(path, output/"converted", args.conversion_python.resolve())
        config = ROOT/"proj_cm55"/"design.mtbml"
        write_config(tflite, config)
        generated = ROOT/"proj_cm55"/"mtb_ml_gen"
        try:
            cli = find_ml_cli(args.ml_cli)
        except FileNotFoundError:
            if args.require_ml_cli or args.ml_cli: raise
            from embed_tflite import embed_tflite
            embed_tflite(tflite, generated)
            generator = "headless float32 TFLite embedding (ML Configurator unavailable)"
            print("ML_PACK_ABSENT: using float32 embedding with Infineon MTB ML runtime")
        else:
            subprocess.run([str(cli), "-c", str(config), "--convert", "-o", str(generated)],
                           cwd=ROOT/"proj_cm55", check=True, timeout=600)
            generator = "ml-configurator-cli"
        models = generated/"mtb_ml_models"
        if not list(models.glob("ECG_CNN_tflm_model_float.c*")):
            raise FileNotFoundError("ML CLI did not produce ECG_CNN_tflm_model_float.c/cpp")
        if not list(models.glob("ECG_CNN_tflm_model_float.h")):
            raise FileNotFoundError("Generated float32 model header absent")
        manifest = {"source": args.source.name, "weights": args.weights.name,
                    "weights_sha256": hashlib.sha256(args.weights.read_bytes()).hexdigest(),
                    "input": [1,1,256], "output": "sigmoid probability; threshold > 0.5",
                    "preprocessing": "population Z-score, epsilon 1e-8; 200 Hz",
                    "precision": "float32", "generator": generator,
                    "libraries": ML_LIBRARY_REFS,
                    "hardware_validated": False}
        (output/"manifest.json").write_text(json.dumps(manifest, indent=2))
        for library, ref in ML_LIBRARY_REFS.items():
            (ROOT/"proj_cm55"/"deps"/f"{library}.mtb").write_text(
                f"mtb://{library}#{ref}#$$ASSET_REPO$$/{library}/latest-v3.X\n")
        enabled.write_text("#ifndef ECG_MODEL_ENABLED_H\n#define ECG_MODEL_ENABLED_H\n#define ECG_ENABLE_CNN 1\n#endif\n")
        print("MODEL_GENERATION_OK: CNN enabled; build and hardware test still required")
        return 0
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
        return 1

if __name__ == "__main__": sys.exit(main())
