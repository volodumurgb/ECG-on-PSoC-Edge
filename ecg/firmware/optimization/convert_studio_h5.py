"""Convert the existing graph to standard Keras layers accepted by Studio imc.

Only framework layout serialization changes: OIK -> KIO Conv1D weights;
the first Dense kernel is serialized for NLC Flatten order instead of NCL.
The PyTorch class and checkpoint stay byte-for-byte unchanged.
"""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL","3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS","0")
import json
from pathlib import Path
import numpy as np
import tf_keras as keras

ROOT=Path(__file__).resolve().parents[1]
target=ROOT/"optimization/artifacts/studio_h5"

def main():
    graph=json.loads((target/"existing_graph.json").read_text())
    weights=np.load(target/"existing_weights.npz")
    source=keras.Input(shape=(256,1),name="ecg")
    x=source; flatten_layout=None
    for item in graph:
        name=item["name"]; op=item["op"]; prefix=item.get("target","")
        parameters=None
        if op=="Conv1d":
            if item["groups"]!=1 or item["stride"]!=1 or item["padding"]!=item["kernel"]//2:
                raise ValueError("Unrecognized Conv1D layout contract")
            layer=keras.layers.Conv1D(item["out_channels"],item["kernel"],padding="same",
                   dilation_rate=item["dilation"],use_bias=item["bias"],name=name)
            parameters=[weights[prefix+".weight"].transpose(2,1,0)]
            if item["bias"]: parameters.append(weights[prefix+".bias"])
        elif op=="BatchNorm1d":
            layer=keras.layers.BatchNormalization(epsilon=item["epsilon"],name=name)
            parameters=[weights[prefix+suffix] for suffix in (".weight",".bias",".running_mean",".running_var")]
        elif op=="MaxPool1d":
            if item["padding"] or item["ceil_mode"]: raise ValueError("Unrecognized pooling")
            layer=keras.layers.MaxPool1D(item["kernel"],strides=item["stride"],name=name)
        elif op=="ReLU": layer=keras.layers.Activation("relu",name=name)
        elif op=="Sigmoid": layer=keras.layers.Activation("sigmoid",name=name)
        elif op=="FlattenNCL":
            _,channels,length=item["input_shape"]
            flatten_layout=(channels,length)
            layer=keras.layers.Flatten(name=name)
        elif op=="Linear":
            layer=keras.layers.Dense(item["out_features"],use_bias=item["bias"],name=name)
            kernel=weights[prefix+".weight"].T
            if flatten_layout:
                channels,length=flatten_layout
                kernel=kernel.reshape(channels,length,-1).transpose(1,0,2).reshape(length*channels,-1)
                flatten_layout=None
            parameters=[kernel]
            if item["bias"]: parameters.append(weights[prefix+".bias"])
        else: raise ValueError(f"Unsupported original op {op}")
        x=layer(x)
        if parameters is not None: layer.set_weights(parameters)
    model=keras.Model(source,x,name="existing_ecg_net")
    probes=np.load(target/"evaluation_reference.npz")
    actual=model(probes["x"].transpose(0,2,1),training=False).numpy()
    expected=probes["y"]
    np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
    if not np.array_equal(actual>0.5,expected>0.5): raise ValueError("Framework conversion changed classification")
    model.save(target/"ecg_cnn_studio.h5",include_optimizer=False)
    report={"source":"existing PyTorch FX graph", "samples":len(actual),
            "max_absolute_error":float(np.abs(actual-expected).max()),
            "classification_agreement":1.0,"architecture_changed":False,"retrained":False}
    (target/"parity.json").write_text(json.dumps(report,indent=2))
    print("STUDIO_H5_PARITY_OK",report)

if __name__=="__main__": main()
