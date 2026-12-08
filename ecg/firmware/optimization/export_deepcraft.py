"""Installed Studio native-C path and documented Model Converter NPU command.

Studio imc 5.14 generates standalone CPU C. It does not invoke Ethos-U55.
NPU codegen requires the separate dcmc tool; absence is an explicit failure.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
ARTIFACTS=ROOT/"optimization/artifacts"

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=("studio","npu"),default="studio")
    parser.add_argument("--imc",type=Path,default=Path.home()/"AppData/Local/Programs/Imagimob Studio/imc.exe")
    parser.add_argument("--converter-python",type=Path,default=ROOT/".model-converter/Scripts/python.exe")
    parser.add_argument("--dcmc",default="dcmc")
    args=parser.parse_args()
    output=ROOT/"proj_cm55/generated/deepcraft"
    report={"backend":"deepcraft","mode":args.mode,"architecture_changed":False,"retrained":False}
    try:
        if args.mode=="npu":
            npu_output=ROOT/"proj_cm55/generated/deepcraft_npu"
            command=[args.dcmc,"-m",str(ROOT/"model_artifacts/converted/ecg_cnn.tflite"),
                     "-o",str(npu_output),"-t","PsocEdgeM55U55","--target-api","imagimob",
                     "--prefix","ECGDC_","-n","ecg_model",
                     "--c-data",str(ARTIFACTS/"calibration_nhwc.npz"),"--c-max-samples","1024",
                     "--quantize-type","int8x8","--npu-system-config","Pse8xSOCMEM200MHzQUADXIP"]
            (ARTIFACTS/"deepcraft_npu_command.json").write_text(json.dumps(command,indent=2))
            if not shutil.which(args.dcmc) and not Path(args.dcmc).is_file():
                raise FileNotFoundError("DEEPCRAFT Model Converter dcmc is not installed; Studio imc is a different compiler")
            subprocess.run(command,check=True,timeout=600)
            report.update(status="npu_codegen_completed",hardware_measured=False,
                          next_step="Inspect generated API and bind generated/deepcraft_npu; do not use the legacy Studio API adapter")
        else:
            subprocess.run([sys.executable,str(ROOT/"optimization/export_graph.py")],check=True)
            subprocess.run([str(args.converter_python),str(ROOT/"optimization/convert_studio_h5.py")],check=True,timeout=300)
            output.mkdir(parents=True,exist_ok=True)
            command=[str(args.imc),str(ARTIFACTS/"studio_h5/ecg_cnn_studio.h5"),"--no-pre",
                     "--prefix","ECGDC_","--out-c-file",str(output/"ecg_model.c"),
                     "--out-h-file",str(output/"ecg_model.h"),"--list-memory","--list-api","--list-summary"]
            result=subprocess.run(command,capture_output=True,text=True,encoding="utf-8",errors="replace",timeout=300)
            log=result.stdout+result.stderr
            (ARTIFACTS/"studio_compile.log").write_text(log,encoding="utf-8")
            if result.returncode: raise RuntimeError(log)
            memory=re.search(r"Buffers\s+(\d+) bytes",log)
            if not memory: raise ValueError("Studio did not report its planned workspace")
            header=(output/"ecg_model.h").read_text()
            if "void ECGDC_compute(" not in header or "void ECGDC_init(void)" not in header:
                raise ValueError("Generated API differs from verified Studio 5.14 binding")
            (output/"ecg_model_memory.h").write_text(
                "#ifndef ECG_MODEL_MEMORY_H\n#define ECG_MODEL_MEMORY_H\n"
                f"#define ECGDC_WORKSPACE_BYTES {memory[1]}u\n#endif\n")
            report.update(status="native_c_generated",npu_accelerated=False,
                          weights_sha256=hashlib.sha256((ROOT/"model_artifacts/ecg_model_best.pth").read_bytes()).hexdigest(),
                          model_class_sha256=hashlib.sha256((ROOT/"model_artifacts/user_ecg_net.py").read_bytes()).hexdigest(),
                          compiler="Studio imc 5.14.5788.0",workspace_bytes=int(memory[1]),
                          source_sha256=hashlib.sha256((output/"ecg_model.c").read_bytes()).hexdigest(),
                          code_generation_command=command,hardware_measured=False)
        code=0
    except Exception as error:
        report.update(status="blocked",error=str(error)); print(f"FAIL: {error}",file=sys.stderr); code=1
    (ARTIFACTS/f"deepcraft_{args.mode}_status.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2)); return code

if __name__=="__main__": sys.exit(main())
