"""Validate actual compiler-generated C against the existing PyTorch model."""
import ctypes
import json
from pathlib import Path
import subprocess
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
output=ROOT/"optimization/artifacts/studio_native_host.dll"
subprocess.run(["gcc","-O3","-shared",str(ROOT/"proj_cm55/generated/deepcraft/ecg_model.c"),"-lm","-o",str(output)],check=True)
library=ctypes.CDLL(str(output))
library.ECGDC_init()
pointer=ctypes.POINTER(ctypes.c_float)
library.ECGDC_compute.argtypes=[pointer,pointer]
library.ECGDC_compute.restype=None
data=np.load(ROOT/"optimization/artifacts/studio_h5/evaluation_reference.npz")
scores=[]
for source in data["x"]:
    x=np.ascontiguousarray(source.reshape(256),dtype=np.float32)
    result=np.zeros(1,dtype=np.float32)
    library.ECGDC_compute(x.ctypes.data_as(pointer),result.ctypes.data_as(pointer))
    scores.append(result[0])
actual=np.asarray(scores).reshape(-1,1)
np.testing.assert_allclose(actual,data["y"],rtol=1e-4,atol=1e-5)
assert np.array_equal(actual>0.5,data["y"]>0.5)
report={"samples":len(scores),"max_absolute_error":float(np.abs(actual-data["y"]).max()),
        "classification_agreement":1.0,"compiled_c_tested":True,"target_timing_measured":False}
(ROOT/"optimization/artifacts/studio_c_parity.json").write_text(json.dumps(report,indent=2))
print("STUDIO_NATIVE_C_PARITY_OK",report)
