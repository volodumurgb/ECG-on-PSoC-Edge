"""Export trusted local weights to Keras, DEEPCRAFT Studio CPU C and ONNX."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GENERATED = ROOT / "firmware/proj_cm55/generated/compact"
OUT = HERE / "artifacts"


def keras_stage():
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    import tf_keras as keras

    with np.load(OUT / "export_inputs.npz") as data:
        channels, kernels, pools = (data[name] for name in ("channels", "kernels", "pools"))
        source = keras.Input(shape=(256, 3), batch_size=1, name="ecg_rr")
        x = source
        for i, (channel, kernel, pool) in enumerate(zip(channels, kernels, pools)):
            conv = keras.layers.Conv1D(int(channel), int(kernel), padding="same")
            x = conv(x)
            conv.set_weights([data[f"blocks.{i}.0.weight"].transpose(2, 1, 0), data[f"blocks.{i}.0.bias"]])
            bn = keras.layers.BatchNormalization(epsilon=1e-5)
            x = bn(x)
            bn.set_weights([data[f"blocks.{i}.1.{name}"] for name in ("weight", "bias", "running_mean", "running_var")])
            x = keras.layers.Activation("relu")(x)
            x = keras.layers.MaxPool1D(int(pool))(x)
        x = keras.layers.Flatten()(x)
        dense = keras.layers.Dense(24, activation="relu")
        x = dense(x)
        dense.set_weights([data["head.1.weight"].T.reshape(16, 16, 24).transpose(1, 0, 2).reshape(256, 24),
                           data["head.1.bias"]])
        output = keras.layers.Dense(4, name="beat_logits")
        x = output(x)
        output.set_weights([data["head.3.weight"].T, data["head.3.bias"]])
        model = keras.Model(source, x)
        # Batch probes with a dynamic input call. The exported model is static batch 1.
        actual = np.vstack([model(window[None], training=False).numpy() for window in data["x"].transpose(0, 2, 1)])
        expected = data["logits"]
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=1e-4)
        np.testing.assert_array_equal(actual.argmax(1), expected.argmax(1))
        model.save(OUT / "compact_studio.h5", include_optimizer=False)
        print(f"Keras/PyTorch max absolute error: {np.abs(actual - expected).max():.8g}")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keras-stage", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--converter-python", type=Path)
    parser.add_argument("--imc", type=Path, default=Path.home() / "AppData/Local/Programs/Imagimob Studio/imc.exe")
    args = parser.parse_args()
    if args.keras_stage:
        keras_stage()
        return
    if args.converter_python is None:
        parser.error("--converter-python must point to a Python with tf_keras")

    import onnxruntime as ort
    import torch
    from model import CHANNELS, KERNELS, POOLS, CLASSES, FS, load_model, model_input

    torch.set_num_threads(1)
    checkpoint = OUT / "compact.pth"
    model = load_model(checkpoint)
    with np.load(HERE / "data/test.npz") as data:
        indices = np.sort(np.concatenate([np.flatnonzero(data["y"] == i)[:24] for i in range(len(CLASSES))]))
        raw, rr = data["raw"][indices], data["rr"][indices]
    x = model_input(raw, rr)
    with torch.inference_mode():
        logits = model(torch.from_numpy(x)).numpy()
    np.savez(OUT / "export_inputs.npz", raw=raw, rr=rr, x=x, logits=logits,
             channels=CHANNELS, kernels=KERNELS, pools=POOLS,
             **{name: value.numpy() for name, value in model.state_dict().items()})

    onnx_path = OUT / "compact.onnx"
    torch.onnx.export(model, (torch.from_numpy(x[:1]),), str(onnx_path), input_names=["ecg_rr"],
                      output_names=["beat_logits"], opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    onnx = ort.InferenceSession(str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"])
    actual = np.vstack([onnx.run(None, {"ecg_rr": row[None]})[0] for row in x])
    np.testing.assert_allclose(actual, logits, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(actual.argmax(1), logits.argmax(1))
    subprocess.run([str(args.converter_python), str(Path(__file__).resolve()), "--keras-stage"], check=True)

    GENERATED.mkdir(parents=True, exist_ok=True)
    source = GENERATED / "compact_model.c"
    header = GENERATED / "compact_model.h"
    command = [str(args.imc), str(OUT / "compact_studio.h5"), "--no-pre", "--prefix", "ECGC_",
               "--out-c-file", str(source), "--out-h-file", str(header), "--list-memory", "--list-api", "--list-summary"]
    run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
    log = run.stdout + run.stderr
    (OUT / "deepcraft_compile.log").write_text(log, encoding="utf-8")
    if run.returncode:
        raise RuntimeError(log)
    memory = re.search(r"Buffers\s+(\d+) bytes", log)
    if memory is None or "ECGC_compute" not in header.read_text(encoding="utf-8-sig"):
        raise ValueError(f"Could not identify Studio C API or workspace\n{log}")
    workspace = GENERATED / "compact_memory.h"
    workspace.write_text(f"#define ECG_COMPACT_WORKSPACE {memory[1]}u\n", encoding="ascii")
    meta = {"classes": list(CLASSES), "sample_rate": FS, "input_c": [1, 256, 3],
            "input_onnx": [1, 3, 256], "output": "four logits", "compiler": header.read_text(encoding="utf-8-sig").splitlines()[1].strip("* "),
            "workspace_bytes": int(memory[1]), "npu": False, "onnx_probes": len(x),
            "onnx_max_abs_error": float(np.max(np.abs(actual - logits))),
            "sha256": {path.name: digest(path) for path in (checkpoint, onnx_path, source, header, workspace)}}
    (GENERATED / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
