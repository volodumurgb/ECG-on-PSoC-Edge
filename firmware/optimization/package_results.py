"""Package the verified source overlay, real generated code, reports and logs."""
import hashlib
import json
from pathlib import Path
import zipfile
ROOT=Path(__file__).resolve().parents[1]
DESTINATION=Path(r"D:/science/ScienceProject/output/edge_runtime_optimization_2026-10-22")

def main():
    DESTINATION.mkdir(parents=True,exist_ok=True)
    source_files=[
        "proj_cm55/Makefile","proj_cm55/ecg_nn.mk","proj_cm55/main.c",
        "proj_cm55/nn_inference.c","proj_cm55/nn_inference.h",
        "proj_cm33_ns/main.c","proj_cm33_ns/ecg_nn_trigger.h","proj_cm33_ns/ecg_ring_buffer.h",
        "proj_cm33_ns/PanTompkins.c","proj_cm33_ns/PanTompkins.h","common.mk",
        "shared/ecg_config.h","shared/ecg_model_enabled.h","shared/ecg_ipc.h",
        "shared/ecg_runtime_config.h","shared/ecg_nn_metrics.h",
        "pc_to_mcu_pipeline.py","auto_test_pipeline.py","export_model.py",
        "model_artifacts/user_ecg_net.py","model_artifacts/ecg_model_best.pth",
        "model_artifacts/manifest.json","model_artifacts/converted/ecg_cnn.tflite"]
    source_files += [str(p.relative_to(ROOT)).replace('\\','/') for directory in
                     (ROOT/"proj_cm55/runtime",ROOT/"proj_cm55/generated/deepcraft")
                     for p in directory.iterdir() if p.suffix in (".c",".h")]
    source_files += [str(p.relative_to(ROOT)).replace('\\','/') for p in
                     (ROOT/"proj_cm55/mtb_ml_gen/mtb_ml_models").iterdir() if p.suffix in (".c",".h")]
    source_files += [str(p.relative_to(ROOT)).replace('\\','/') for p in
                     (ROOT/"optimization").rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.suffix not in ('.dll','.pyc')]
    source_files=list(dict.fromkeys(source_files))
    code_document=DESTINATION/"COMPLETE_SOURCE.md"
    with code_document.open('w',encoding='utf-8') as file:
        file.write((ROOT/"optimization/README.md").read_text(encoding='utf-8'))
        file.write('\n\n# Complete integration source\n')
        for name in source_files:
            path=ROOT/name
            if 'generated/' in name or 'mtb_ml_gen/' in name or 'artifacts/' in name: continue
            if path.suffix=='.md': continue
            if name.startswith('model_artifacts/') or name in ('pc_to_mcu_pipeline.py','auto_test_pipeline.py','export_model.py'): continue
            if name.endswith(('PanTompkins.c','PanTompkins.h')): continue
            language={'.c':'c','.h':'c','.py':'python','.ps1':'powershell','.mk':'makefile','.json':'json'}.get(path.suffix,'text')
            file.write(f'\n\n## {name}\n\n```{language}\n')
            file.write(path.read_text(encoding='utf-8-sig'))
            file.write('\n```\n')
    archive=DESTINATION/"ECG_RUNTIME_OPTIMIZATION.zip"
    with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as file:
        for name in source_files: file.write(ROOT/name,name)
        file.write(code_document,'COMPLETE_SOURCE.md')
    with zipfile.ZipFile(archive) as file:
        if file.testzip() is not None: raise RuntimeError('Archive integrity failure')
    for source in ('optimization/BENCHMARK_REPORT.md','optimization/artifacts/runtime_comparison.json'):
        (DESTINATION/Path(source).name).write_bytes((ROOT/source).read_bytes())
    (DESTINATION/"archive_sha256.txt").write_text(hashlib.sha256(archive.read_bytes()).hexdigest()+'\n')
    print(archive);print(code_document)

if __name__=='__main__':main()
