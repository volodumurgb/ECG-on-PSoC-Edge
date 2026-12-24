"""Export this new three-class model to standalone CPU C using installed Studio.

Uses a separate output directory and ECGAB_ prefix. Does not modify firmware.
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "artifacts"


def keras_stage():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tf_keras as keras
    weights = np.load(OUTPUT / "weights_for_keras.npz")
    source = keras.Input(shape=(256, 1), batch_size=1, name="ecg")
    x = source
    for i, channels in enumerate((16, 32, 64), 1):
        conv = keras.layers.Conv1D(channels, 5, padding="same", name=f"conv{i}")
        x = conv(x)
        conv.set_weights([weights[f"conv{i}.weight"].transpose(2, 1, 0), weights[f"conv{i}.bias"]])
        bn = keras.layers.BatchNormalization(epsilon=1e-5, name=f"bn{i}")
        x = bn(x)
        bn.set_weights([weights[f"bn{i}.{name}"] for name in ("weight", "bias", "running_mean", "running_var")])
        x = keras.layers.Activation("relu", name=f"relu{i}")(x)
        x = keras.layers.MaxPool1D(2, name=f"pool{i}")(x)
    x = keras.layers.Flatten(name="flatten")(x)
    dense = keras.layers.Dense(32, activation="relu", name="fc1")
    x = dense(x)
    # Preserve NCL flatten order mathematically while serializing NLC Keras data.
    kernel = weights["fc1.weight"].T.reshape(64, 32, 32).transpose(1, 0, 2).reshape(2048, 32)
    dense.set_weights([kernel, weights["fc1.bias"]])
    head = keras.layers.Dense(3, name="fc2")
    x = head(x)
    head.set_weights([weights["fc2.weight"].T, weights["fc2.bias"]])
    model = keras.Model(source, x, name="experimental_nsv")
    probes = np.load(OUTPUT / "export_probes.npz")
    actual = model.predict(probes["x"].transpose(0, 2, 1), batch_size=1, verbose=0)
    np.testing.assert_allclose(actual, probes["logits"], atol=1e-4, rtol=1e-4)
    if not np.array_equal(actual.argmax(1), probes["logits"].argmax(1)):
        raise ValueError("Keras conversion changed a class")
    model.save(OUTPUT / "beat_cnn_studio.h5", include_optimizer=False)
    (OUTPUT / "keras_parity.json").write_text(json.dumps({
        "samples": len(actual), "max_absolute_error": float(np.abs(actual - probes["logits"]).max()),
        "classification_agreement": 1.0}, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--keras-stage", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--converter-python", type=Path,
                   default=HERE.parent / "firmware/.model-converter/Scripts/python.exe")
    p.add_argument("--imc", type=Path, default=Path.home() / "AppData/Local/Programs/Imagimob Studio/imc.exe")
    args = p.parse_args()
    if args.keras_stage:
        keras_stage()
        return
    for path in (args.converter_python, args.imc):
        if not path.is_file():
            p.error(f"{path} not found; see README.md, 'Repeat training and export'")
    import torch
    from model import load_model
    model = load_model(OUTPUT / "beat_cnn_best.pth")
    np.savez(OUTPUT / "weights_for_keras.npz", **{k: v.numpy() for k, v in model.state_dict().items()})
    subprocess.run([str(args.converter_python), str(Path(__file__).resolve()), "--keras-stage"], check=True, timeout=300)
    generated = HERE / "generated"
    generated.mkdir(exist_ok=True)
    command = [str(args.imc), str(OUTPUT / "beat_cnn_studio.h5"), "--no-pre", "--prefix", "ECGAB_",
               "--out-c-file", str(generated / "beat_model.c"), "--out-h-file", str(generated / "beat_model.h"),
               "--list-memory", "--list-api", "--list-summary"]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    log = result.stdout + result.stderr
    (OUTPUT / "deepcraft_compile.log").write_text(log, encoding="utf-8")
    if result.returncode:
        raise RuntimeError(log)
    workspace = re.search(r"Buffers\s+(\d+) bytes", log)
    if workspace is None:
        raise ValueError("Compiler workspace report missing")
    # Verify the exact generated C and the normalized-int16 wrapper on host.
    dll = OUTPUT / "beat_native_host.dll"
    subprocess.run(["gcc", "-O3", "-Wall", "-Wextra", "-shared", str(generated / "beat_model.c"),
                    str(HERE / "ecg_anomaly_infer.c"), "-lm", "-o", str(dll)], check=True, timeout=120)
    library = ctypes.CDLL(str(dll))
    pointer = ctypes.POINTER(ctypes.c_float)
    library.ECGAB_init.argtypes = []
    library.ECGAB_init.restype = None
    library.ECGAB_compute.argtypes = [pointer, pointer]
    library.ECGAB_compute.restype = None
    library.ECGAB_init()
    library.ecg_anomaly_init.argtypes = []
    library.ecg_anomaly_init.restype = None
    library.ecg_anomaly_predict.argtypes = [ctypes.POINTER(ctypes.c_int16), pointer]
    library.ecg_anomaly_predict.restype = ctypes.c_int
    blank = np.zeros(256, dtype=np.int16)
    blank_output = np.zeros(3, dtype=np.float32)
    if library.ecg_anomaly_predict(blank.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                                   blank_output.ctypes.data_as(pointer)) != -1:
        raise ValueError("Wrapper failed to reject use before initialization")
    library.ecg_anomaly_init()
    if library.ecg_anomaly_predict(None, blank_output.ctypes.data_as(pointer)) != -2:
        raise ValueError("Wrapper failed to reject null input")
    if library.ecg_anomaly_predict(blank.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), None) != -2:
        raise ValueError("Wrapper failed to reject null output")
    if library.ecg_anomaly_predict(blank.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                                   blank_output.ctypes.data_as(pointer)) != -3:
        raise ValueError("Wrapper failed to reject constant ECG")
    probes = np.load(OUTPUT / "export_probes.npz")
    outputs = []
    for source, raw, reference in zip(probes["x"], probes["raw"], probes["logits"]):
        x = np.ascontiguousarray(source.reshape(256), dtype=np.float32)
        actual = np.zeros(3, dtype=np.float32)
        library.ECGAB_compute(x.ctypes.data_as(pointer), actual.ctypes.data_as(pointer))
        outputs.append(actual.copy())
        raw = np.ascontiguousarray(raw, dtype=np.int16)
        classification = library.ecg_anomaly_predict(raw.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), actual.ctypes.data_as(pointer))
        if classification != int(reference.argmax()):
            raise ValueError("Int16 C wrapper changed a class")
        np.testing.assert_allclose(actual, reference, atol=1e-4, rtol=1e-4)
    actual = np.stack(outputs)
    np.testing.assert_allclose(actual, probes["logits"], atol=1e-4, rtol=1e-4)
    if not np.array_equal(actual.argmax(1), probes["logits"].argmax(1)):
        raise ValueError("Generated C changed a class")
    report = {"samples": len(actual), "max_absolute_error": float(np.abs(actual - probes["logits"]).max()),
              "classification_agreement": 1.0, "int16_wrapper_tested": True, "fault_checks_tested": True,
              "workspace_bytes": int(workspace[1]),
              "npu_accelerated": False, "hardware_deployed": False, "code_generation_command": command}
    (OUTPUT / "deepcraft_parity.json").write_text(json.dumps(report, indent=2))
    print("DEEPCRAFT_C_PARITY_OK", json.dumps(report))


if __name__ == "__main__":
    main()
