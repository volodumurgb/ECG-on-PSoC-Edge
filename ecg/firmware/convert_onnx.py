#!/usr/bin/env python3
"""Isolated ONNX -> float32 TFLite conversion and numerical parity gate."""
import os
from pathlib import Path
import shutil
import sys
import numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

def main():
    source, output = (Path(value).resolve() for value in sys.argv[1:])
    output.mkdir(parents=True, exist_ok=True)
    from onnx2tf import convert
    convert(input_onnx_file_path=str(source), output_folder_path=str(output),
            tflite_backend="flatbuffer_direct", non_verbose=True)
    candidates = list(output.glob("*_float32.tflite"))
    if len(candidates) != 1: raise RuntimeError(f"Expected one float32 TFLite: {candidates}")
    from ai_edge_litert.interpreter import Interpreter
    interpreter = Interpreter(model_path=str(candidates[0]))
    interpreter.allocate_tensors()
    inputs, outputs = interpreter.get_input_details(), interpreter.get_output_details()
    if len(inputs) != 1 or len(outputs) != 1: raise RuntimeError("Expected single input/output")
    shape = tuple(inputs[0]["shape"])
    if shape not in ((1,1,256), (1,256,1)): raise RuntimeError(f"Unexpected input {shape}")
    if inputs[0]["dtype"] != np.float32 or outputs[0]["dtype"] != np.float32:
        raise RuntimeError("Float32 precision required")
    probes = np.load(source.with_suffix(".validation.npz"))
    max_error = 0.0
    for sample, expected in zip(probes["inputs"], probes["outputs"]):
        if shape == (1,256,1): sample = sample.transpose(0,2,1)
        interpreter.set_tensor(inputs[0]["index"], sample.copy())
        interpreter.invoke()
        actual = interpreter.get_tensor(outputs[0]["index"])
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
        if not np.array_equal(actual > 0.5, expected > 0.5):
            raise RuntimeError("Conversion changed classification")
        max_error = max(max_error, float(np.max(np.abs(actual-expected))))
    shutil.copyfile(candidates[0], output/"ecg_cnn.tflite")
    print(f"TFLITE_PARITY_OK: {len(probes['inputs'])} inputs, max error {max_error:g}, input={shape}")

if __name__ == "__main__": main()
