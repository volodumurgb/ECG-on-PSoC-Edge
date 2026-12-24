"""Full-integer PTQ alternative input for the DeepGate compiler beta frontend.

Does not claim that DeepGate C code has been generated or target-benchmarked.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS","0")
from pathlib import Path
import json
import numpy as np
import tensorflow as tf
import tf_keras

ROOT=Path(__file__).resolve().parents[1]
ARTIFACTS=ROOT/"optimization/artifacts"

def main():
    model=tf_keras.models.load_model(ARTIFACTS/"studio_h5/ecg_cnn_studio.h5",compile=False)
    calibration=np.load(ARTIFACTS/"calibration.npz")["x"]
    def representative():
        for x in calibration: yield [x[np.newaxis].transpose(0,2,1).copy()]
    converter=tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations=[tf.lite.Optimize.DEFAULT]
    converter.representative_dataset=representative
    converter.target_spec.supported_ops=[tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type=tf.int8
    converter.inference_output_type=tf.int8
    output=ARTIFACTS/"deepgate"; output.mkdir(parents=True,exist_ok=True)
    path=output/"ecg_cnn_full_int8.tflite"
    path.write_bytes(converter.convert())
    interpreter=tf.lite.Interpreter(model_path=str(path))
    interpreter.allocate_tensors()
    input_info=interpreter.get_input_details()[0]; output_info=interpreter.get_output_details()[0]
    if input_info["dtype"]!=np.int8 or output_info["dtype"]!=np.int8:
        raise RuntimeError("DeepGate beta requires int8 I/O")
    if any(t["dtype"] in (np.float32,np.float16,np.float64) for t in interpreter.get_tensor_details()):
        raise RuntimeError("Model still contains floating tensors")
    source=np.load(ARTIFACTS/"evaluation_target.npz")
    scale,zero=input_info["quantization"]; out_scale,out_zero=output_info["quantization"]
    scores=[]
    for x in source["x"]:
        quantized=np.clip(np.rint(x[np.newaxis].transpose(0,2,1)/scale)+zero,-128,127).astype(np.int8)
        interpreter.set_tensor(input_info["index"],quantized)
        interpreter.invoke()
        scores.append(float((int(interpreter.get_tensor(output_info["index"])[0,0])-out_zero)*out_scale))
    y=source["y"].astype(int); prediction=np.asarray(scores)>0.5
    tp=int(((y==1)&prediction).sum()); fp=int(((y==0)&prediction).sum()); fn=int(((y==1)&~prediction).sum())
    report={"artifact":path.relative_to(ROOT).as_posix(),"status":"compiler_input_prepared", "full_int8":True,
            "compiler_executed":False,"hardware_measured":False,
            "host_tflite_accuracy":float((prediction==y).mean()),"host_tflite_f1":2*tp/max(1,2*tp+fp+fn),
            "evaluation_samples":len(y),"input_scale":scale,"input_zero_point":zero,
            "output_scale":out_scale,"output_zero_point":out_zero,
            "note":"These are host LiteRT metrics for the candidate, not DeepGate engine measurements"}
    (output/"tflite_candidate.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=="__main__": main()
