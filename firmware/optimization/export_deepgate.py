"""Run the real dg PTQ/export API on the existing model, without graph edits.

Compiler/codegen is a separate DeepGate platform step, not supplied by dg.
Failure is recorded explicitly; no fake C runtime is generated as a fallback.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import traceback
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from export_model import load_existing_model, DEFAULT_SOURCE, DEFAULT_WEIGHTS

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path,default=Path(__file__).parent/"artifacts/calibration.npz")
    args = parser.parse_args()
    output = Path(__file__).parent/"artifacts/deepgate"
    output.mkdir(parents=True,exist_ok=True)
    before = hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest()
    status = {"backend":"deepgate", "weights_sha256":before, "retrained":False,
              "architecture_changed":False, "compiler_executed":False,
              "generated_c_available":False}
    try:
        import dg
        status["sdk_version"] = dg.__version__
        model = load_existing_model(DEFAULT_SOURCE, DEFAULT_WEIGHTS)
        x = np.load(args.calibration)["x"].astype(np.float32)
        dataset = torch.utils.data.TensorDataset(torch.from_numpy(x))
        quantized = dg.post_training_quantize(model, dataset, num_samples=len(x),batch_size=64)
        schema = dg.export(quantized,input_boundary="float32",output_boundary="float32")
        (output/"schema.json").write_text(json.dumps(schema,indent=2))
        status.update(status="schema_exported",next_step="Compile schema on the DeepGate platform for Cortex-M55 and obtain C artifacts")
        print("SCHEMA_EXPORTED: not yet a compiled runtime")
        exit_code = 0
    except Exception as error:
        status.update(status="export_failed",error_type=type(error).__name__,error=str(error))
        (output/"export_error.txt").write_text(traceback.format_exc(),encoding="utf-8")
        print(f"DEEPGATE_EXPORT_FAILED: {type(error).__name__}: {error}",file=sys.stderr)
        exit_code = 1
    if hashlib.sha256(DEFAULT_WEIGHTS.read_bytes()).hexdigest() != before:
        raise RuntimeError("Existing checkpoint was modified")
    (output/"status.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
    return exit_code

if __name__ == "__main__": sys.exit(main())
