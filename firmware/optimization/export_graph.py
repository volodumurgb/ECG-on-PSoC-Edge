"""Serialize the EXISTING FX inference graph for a Keras framework conversion.

No replacement architecture, optimization or training. Fail on unfamiliar ops.
"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.fx.passes.shape_prop import ShapeProp
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from export_model import load_existing_model,DEFAULT_SOURCE,DEFAULT_WEIGHTS

def main():
    model=load_existing_model(DEFAULT_SOURCE,DEFAULT_WEIGHTS)
    graph=torch.fx.symbolic_trace(model)
    ShapeProp(graph).propagate(torch.zeros(1,1,256))
    nodes=[]
    for n in graph.graph.nodes:
        if n.op in ("placeholder","output"): continue
        if n.op=="call_method" and n.target=="size": continue
        item={"name":n.name,"shape":list(n.meta["tensor_meta"].shape)}
        if n.op=="call_method" and n.target in ("view","reshape"):
            item.update(op="FlattenNCL",input_shape=list(n.args[0].meta["tensor_meta"].shape))
        elif n.op=="call_module":
            m=graph.get_submodule(n.target); item.update(op=type(m).__name__,target=n.target)
            if isinstance(m,torch.nn.Conv1d):
                item.update(in_channels=m.in_channels,out_channels=m.out_channels,kernel=m.kernel_size[0],
                            stride=m.stride[0],padding=m.padding[0],dilation=m.dilation[0],groups=m.groups,bias=m.bias is not None)
            elif isinstance(m,torch.nn.BatchNorm1d): item.update(epsilon=m.eps)
            elif isinstance(m,torch.nn.MaxPool1d): item.update(kernel=m.kernel_size,stride=m.stride,padding=m.padding,ceil_mode=m.ceil_mode)
            elif isinstance(m,torch.nn.Linear): item.update(out_features=m.out_features,bias=m.bias is not None)
            elif not isinstance(m,(torch.nn.ReLU,torch.nn.Sigmoid)): raise ValueError(f"Unsupported existing module {type(m)}")
        else: raise ValueError(f"Unsupported existing graph node {n}")
        nodes.append(item)
    target=ROOT/"optimization/artifacts/studio_h5"; target.mkdir(parents=True,exist_ok=True)
    (target/"existing_graph.json").write_text(json.dumps(nodes,indent=2))
    np.savez(target/"existing_weights.npz",**{n:t.detach().cpu().numpy() for n,t in model.state_dict().items()})
    x=np.load(ROOT/"optimization/artifacts/evaluation_target.npz")["x"]
    with torch.inference_mode(): y=model(torch.from_numpy(x)).numpy()
    np.savez(target/"evaluation_reference.npz",x=x,y=y)
    print("EXISTING_GRAPH_SERIALIZED: no retraining or architecture changes")

if __name__=="__main__": main()
